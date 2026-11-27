class JobCancelled(Exception):
    """The stream that owned this job closed."""


def ensure_active(cancel):
    if cancel is not None and cancel.is_set():
        raise JobCancelled()
