import unittest

from .transport import worker_channel


class TestTransport(unittest.TestCase):
    def test_plaintext_only_allows_loopback_literals(self):
        for address in ("127.0.0.1:8786", "[::1]:8786"):
            with self.subTest(address=address), worker_channel(address):
                pass
        for address in ("localhost:8786", "10.23.0.10:8786", "0.0.0.0:8786"):
            with self.subTest(address=address), self.assertRaisesRegex(ValueError, "requires a numeric loopback"):
                worker_channel(address)

    def test_partial_tls_fails_without_falling_back(self):
        with self.assertRaisesRegex(ValueError, "must be supplied together"):
            worker_channel("127.0.0.1:8786", ca="only-ca.pem")

    def test_rejects_non_endpoint_targets(self):
        for address in ("unix:///tmp/pokerlab.sock", "127.0.0.1:0", "127.0.0.1:65536", "::1:8786"):
            with self.subTest(address=address), self.assertRaises(ValueError):
                worker_channel(address)
