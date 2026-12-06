from collections import OrderedDict
from contextlib import contextmanager
import errno
import hashlib
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .cancellation import ensure_active


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise URLError("signed artifact redirect refused")


_opener = build_opener(NoRedirect())
_sha256 = re.compile(r"[0-9a-f]{64}\Z")
_block = 1 << 20


class ArtifactTransferError(RuntimeError):
    """A transfer failed; the diagnostic never contains a signed URL."""

    def __init__(self, message, *, retryable=False):
        super().__init__(message)
        self.retryable = retryable


def digest(path: Path, cancel=None):
    h = hashlib.sha256()
    with path.open("rb") as fd:
        while chunk := fd.read(_block):
            ensure_active(cancel)
            h.update(chunk)
    ensure_active(cancel)
    return h.hexdigest()


def _checked_url(url):
    u = urlsplit(url)
    if u.scheme not in ("http", "https") or not u.netloc or u.username or u.password or u.fragment:
        raise ValueError("invalid signed artifact link")
    return url


@contextmanager
def _response(req, operation):
    # Never include presigned URLs in logs/protobuf errors.
    try:
        with _opener.open(req, timeout=60) as reply:
            yield reply
    except HTTPError as exc:
        retryable = exc.code in (408, 429, 500, 502, 503, 504)
        raise ArtifactTransferError(f"artifact {operation} failed: HTTP {exc.code}", retryable=retryable) from None
    except (URLError, TimeoutError, ConnectionError) as exc:
        reason = exc.reason if isinstance(exc, URLError) else exc
        retryable = (isinstance(reason, (TimeoutError, ConnectionError)) or isinstance(reason, OSError)
                     and reason.errno in (errno.ETIMEDOUT, errno.EHOSTUNREACH, errno.ENETUNREACH))
        kind = type(reason).__name__ if isinstance(reason, BaseException) else "URL rejected"
        raise ArtifactTransferError(f"artifact {operation} failed: connection error ({kind})",
                                    retryable=retryable) from None


def upload(path, url, cancel=None, *, attempts=1):
    """Retry a transient staging PUT from byte zero, never from a partial body."""
    if not 1 <= attempts <= 3:
        raise ValueError("invalid artifact upload retry budget")
    url = _checked_url(url)
    for attempt in range(attempts):
        try:
            return _upload_once(path, url, cancel)
        except ArtifactTransferError as exc:
            if not exc.retryable or attempt + 1 == attempts:
                raise
            logging.warning("retrying artifact upload (%d/%d): %s", attempt + 2, attempts, exc)
            delay = .25 * 2**attempt
            if cancel is None:
                time.sleep(delay)
            elif cancel.wait(delay):
                ensure_active(cancel)


def _upload_once(path, url, cancel):
    with path.open("rb") as data:
        def chunks():
            while True:
                ensure_active(cancel)
                chunk = data.read(_block)
                if not chunk:
                    return
                yield chunk

        ensure_active(cancel)
        req = Request(
            url, data=chunks(), method="PUT",
            headers={"Content-Length": str(path.stat().st_size)},
        )
        with _response(req, "upload") as response:
            if response.status not in (200, 201, 204):
                raise ArtifactTransferError("artifact upload did not succeed")


class ArtifactCache:
    """Private scratch space, with a byte-bounded cache of verified files."""

    def __init__(self, root, limit):
        self.root = Path(root)
        self.limit = limit
        self.used = 0
        self.files = OrderedDict()

    @contextmanager
    def fetch(self, link, retain=True, cancel=None):
        ensure_active(cancel)
        if not _sha256.fullmatch(link.sha256) or link.size <= 0:
            raise ValueError("invalid signed artifact metadata")
        key = link.sha256
        if retain and key in self.files:
            path, size = self.files[key]
            if size != link.size:
                raise ValueError("conflicting artifact sizes")
            self.files.move_to_end(key)
            yield path
            return

        fd, name = tempfile.mkstemp(prefix="download-", dir=self.root)
        path = Path(name)
        cached = False
        try:
            h = hashlib.sha256()
            size = 0
            with os.fdopen(fd, "wb") as out:
                req = Request(_checked_url(link.url))
                with _response(req, "download") as response:
                    while True:
                        ensure_active(cancel)
                        chunk = response.read(_block)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > link.size:
                            raise ValueError("artifact is larger than signed metadata")
                        h.update(chunk)
                        out.write(chunk)
            ensure_active(cancel)
            if size != link.size or h.hexdigest() != key:
                raise ValueError("downloaded artifact size or SHA-256 mismatch")
            if retain and size <= self.limit:
                while self.used + size > self.limit:
                    _, (old, n) = self.files.popitem(last=False)
                    old.unlink()
                    self.used -= n
                self.files[key] = (path, size)
                self.used += size
                cached = True
            yield path
        finally:
            if not cached:
                path.unlink(missing_ok=True)
