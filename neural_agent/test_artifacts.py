import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from . import artifacts
from .artifacts import ArtifactCache, upload
from .cancellation import JobCancelled
from .proto.lab_pb2 import ArtifactLink


class TestArtifacts(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.uploaded = None
        self.puts = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                parent.requests.append(self.path)
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "/abcd")
                    self.end_headers()
                    return
                body = self.path.lstrip("/").encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_PUT(self):
                parent.uploaded = self.rfile.read(int(self.headers["Content-Length"]))
                parent.puts.append((self.path, parent.uploaded))
                if self.path == "/transient" and len(parent.puts) == 1:
                    self.send_response(503)
                elif self.path == "/full":
                    self.send_response(507)
                else:
                    self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"

    def link(self, body, path=None):
        return ArtifactLink(url=self.base + "/" + (path or body.decode()),
                            size=len(body), sha256=hashlib.sha256(body).hexdigest())

    def test_cache_fills_only_with_verified_bytes_and_evicts(self):
        with TemporaryDirectory() as d:
            cache = ArtifactCache(d, 6)
            with cache.fetch(self.link(b"abcd")) as first:
                self.assertEqual(first.read_bytes(), b"abcd")
            with cache.fetch(self.link(b"abcd")):
                pass
            self.assertEqual(self.requests, ["/abcd"])
            with cache.fetch(self.link(b"efgh")) as second:
                self.assertEqual(second.read_bytes(), b"efgh")
                self.assertFalse(first.exists())
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                with cache.fetch(self.link(b"nope", "abcd")):
                    self.fail("corrupt download was made available")
            self.assertEqual(cache.used, 4)
            self.assertEqual(list(Path(d).iterdir()), [second])

    def test_upload_and_no_redirect(self):
        with TemporaryDirectory() as d:
            cache = ArtifactCache(d, 0)
            with self.assertRaisesRegex(RuntimeError, "download failed"):
                with cache.fetch(self.link(b"abcd", "redirect")):
                    self.fail("followed redirect from presigned link")
            self.assertEqual(self.requests, ["/redirect"])
            with cache.fetch(self.link(b"abcd"), retain=False) as path:
                upload(path, self.base + "/staging")
                self.assertEqual(self.uploaded, b"abcd")
            self.assertFalse(path.exists())

    def test_cancelled_download_is_not_cached(self):
        cancel = Event()

        class Interrupted(BytesIO):
            def read(self, size):
                cancel.set()
                return super().read(size)

        with TemporaryDirectory() as d:
            cache = ArtifactCache(d, 6)
            link = self.link(b"abcd")
            with patch.object(artifacts, "_response", return_value=Interrupted(b"ab")):
                with self.assertRaises(JobCancelled):
                    with cache.fetch(link, cancel=cancel):
                        self.fail("partial object was published")
            self.assertFalse(list(Path(d).iterdir()))
            self.assertEqual(cache.used, 0)
            with cache.fetch(link) as p:
                self.assertEqual(p.read_bytes(), b"abcd")

    def test_transient_upload_retries_from_byte_zero(self):
        with TemporaryDirectory() as d:
            p = Path(d, "artifact")
            p.write_bytes(b"entire sealed artifact")
            with patch.object(artifacts.time, "sleep"):
                upload(p, self.base + "/transient", attempts=3)
            self.assertEqual(self.puts, [("/transient", p.read_bytes())] * 2)
            with self.assertRaisesRegex(artifacts.ArtifactTransferError, "HTTP 507"):
                upload(p, self.base + "/full", attempts=3)
            self.assertEqual(self.puts[2:], [("/full", p.read_bytes())])


if __name__ == "__main__":
    unittest.main()
