"""Legal job transitions and bounded delivery, independent of any GUI toolkit."""

from collections import OrderedDict
from enum import Enum
from queue import Empty
from threading import Condition, Lock, Thread

from auto_reframe_core.job_models import JobEvent, TaskContext


class JobState(str, Enum):
    IDLE = "idle"
    SCANNING = "scanning"
    PREPARING = "preparing"
    CONFIRMING = "confirming"
    VALIDATING = "validating"
    RUNNING = "running"
    CANCELLING = "cancelling"
    UPDATING = "updating"
    FINISHED = "finished"
    CLOSED = "closed"


_TRANSITIONS = {
    JobState.IDLE: {
        JobState.SCANNING,
        JobState.PREPARING,
        JobState.UPDATING,
        JobState.CLOSED,
    },
    JobState.FINISHED: {
        JobState.SCANNING,
        JobState.PREPARING,
        JobState.UPDATING,
        JobState.CLOSED,
    },
    JobState.SCANNING: {JobState.CANCELLING, JobState.FINISHED},
    JobState.PREPARING: {JobState.CONFIRMING, JobState.CANCELLING, JobState.FINISHED},
    JobState.CONFIRMING: {JobState.VALIDATING, JobState.CANCELLING, JobState.FINISHED},
    JobState.VALIDATING: {JobState.RUNNING, JobState.CANCELLING, JobState.FINISHED},
    JobState.RUNNING: {JobState.CANCELLING, JobState.FINISHED},
    JobState.CANCELLING: {JobState.FINISHED},
    JobState.UPDATING: {JobState.FINISHED},
}


_JOB_TERMINAL_KINDS = frozenset(
    {
        "done",
        "error",
        "cancelled",
        "preflight_error",
        "scan_error",
        "update_install_error",
        "update_check_error",
        "update_staged",
        "update_check_done",
        "scan_done",
        "preflight_done",
        "job_ready",
        "preview_done",
        "preview_error",
    }
)
_VIDEO_TERMINAL_KINDS = frozenset({"completed", "failed", "cancelled", "skipped"})


class EventBuffer:
    """Chronological ordered queue with in-place progress coalescing and non-blocking cancellation."""

    def __init__(self, maxsize=2048, progress_limit=1024):
        self.maxsize = maxsize
        self.progress_limit = progress_limit
        self.lock = Lock()
        self._condition = Condition(self.lock)
        self._items = OrderedDict()
        self._control_count = 0
        self._progress_count = 0
        self._seq = 0
        self._closed = False
        self._cancelled_jobs = OrderedDict()

    @staticmethod
    def _unpack(item):
        if isinstance(item, JobEvent):
            return item.job_id, item.kind, item.payload
        kind, payload = item
        return "", kind, payload

    @staticmethod
    def _coalesce_key(job_id, kind, payload):
        if kind == "update_progress":
            return ("coalesce", job_id, "update_progress")
        if kind == "video_progress":
            event_kind = getattr(payload, "kind", "")
            index = getattr(payload, "index", None)
            if isinstance(index, int) and event_kind in {"queued", "progress"}:
                return ("coalesce", job_id, "video_progress", index)
        return None

    def put(self, item):
        job_id, kind, payload = self._unpack(item)
        key = self._coalesce_key(job_id, kind, payload)
        with self._condition:
            if self._closed:
                return
            if key is not None:
                if job_id in self._cancelled_jobs:
                    return
                if key in self._items:
                    self._items[key] = item
                    self._items.move_to_end(key)
                    return
                self._items[key] = item
                self._progress_count += 1
                if self._progress_count > self.progress_limit:
                    for existing_key in self._items:
                        if existing_key[0] == "coalesce":
                            del self._items[existing_key]
                            self._progress_count -= 1
                            break
                return

            if (
                kind == "video_progress"
                and getattr(payload, "kind", "") in _VIDEO_TERMINAL_KINDS
                and isinstance(getattr(payload, "index", None), int)
            ):
                stale_key = ("coalesce", job_id, "video_progress", payload.index)
                if stale_key in self._items:
                    del self._items[stale_key]
                    self._progress_count -= 1

            if kind in _JOB_TERMINAL_KINDS:
                seq = self._seq
                self._seq += 1
                self._items[("seq", seq)] = item
                self._control_count += 1
                return

            if job_id in self._cancelled_jobs:
                if self._control_count >= self.maxsize:
                    return
                seq = self._seq
                self._seq += 1
                self._items[("seq", seq)] = item
                self._control_count += 1
                return

            while (
                self._control_count >= self.maxsize
                and not self._closed
                and job_id not in self._cancelled_jobs
            ):
                self._condition.wait(timeout=0.05)

            if self._closed or (
                job_id in self._cancelled_jobs and self._control_count >= self.maxsize
            ):
                return
            seq = self._seq
            self._seq += 1
            self._items[("seq", seq)] = item
            self._control_count += 1

    def get_nowait(self):
        with self._condition:
            if not self._items:
                raise Empty
            key, item = self._items.popitem(last=False)
            if key[0] == "coalesce":
                self._progress_count -= 1
            else:
                self._control_count -= 1
                self._condition.notify_all()
            return item

    def cancel_job(self, job_id):
        with self._condition:
            self._cancelled_jobs[job_id] = None
            self._cancelled_jobs.move_to_end(job_id)
            while len(self._cancelled_jobs) > 256:
                self._cancelled_jobs.popitem(last=False)
            stale = [
                key
                for key in self._items
                if key[0] == "coalesce" and key[1] == job_id
            ]
            for key in stale:
                del self._items[key]
                self._progress_count -= 1
            self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def qsize(self):
        with self.lock:
            return len(self._items)


class JobController:
    def __init__(self, event_sink=None, *, log_dir=None):
        self.state = JobState.IDLE
        self.context = None
        self.event_sink = event_sink
        self.log_dir = log_dir
        self.completed = False
        self.close_when_finished = False

    @property
    def busy(self):
        return self.state not in {JobState.IDLE, JobState.FINISHED, JobState.CLOSED}

    def transition(self, state):
        if state not in _TRANSITIONS.get(self.state, set()):
            raise RuntimeError(
                f"不允許的工作狀態轉移：{self.state.value} → {state.value}"
            )
        self.state = state

    def begin(self, state):
        self.transition(state)
        self.context = TaskContext(event_sink=self.event_sink, log_dir=self.log_dir)
        self.completed = False
        return self.context

    def accepts(self, event):
        return (
            self.context is not None
            and event.job_id == self.context.job_id
            and not self.completed
        )

    def finish(self):
        if self.completed:
            return False
        self.transition(JobState.FINISHED)
        self.completed = True
        return True

    def cancel(self, *, close=False):
        if not self.busy or self.state == JobState.UPDATING:
            return
        self.close_when_finished = self.close_when_finished or close
        if self.state == JobState.CANCELLING:
            return
        self.transition(JobState.CANCELLING)
        self.context.cancellation.request()
        owner = getattr(self.event_sink, "__self__", None)
        if isinstance(owner, EventBuffer):
            owner.cancel_job(self.context.job_id)
        Thread(
            target=self.context.cancellation.cancel, name="job-cancel", daemon=True
        ).start()
