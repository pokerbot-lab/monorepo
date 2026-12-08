import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from .replay_audit import AdvantageReplayAudit


class AdvantageReplayAuditTest(unittest.TestCase):
    def test_counts_distinct_positions_and_observations_separately(self):
        a = (b"same observation", [0.0], 3)
        b = (b"same observation", [0.0], 3)
        c = (b"other observation", [0.1], 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.pt"
            audit = AdvantageReplayAudit([a, b, c], path)
            audit.record([b, a, b])
            audit.record([c, a])
            audit.report(2, path, "test-sha", 0.1)
            audit.finish()
            r, = json.loads(path.with_suffix(".replay.json").read_text())
        self.assertEqual(r["draws"], 5)
        self.assertEqual(r["distinct_rows"], 3)
        self.assertEqual(r["distinct_observations"], 2)
        self.assertEqual(r["ordered_positions_sha256"],
                         hashlib.sha256(struct.pack("<5I", 1, 0, 1, 2, 0)).hexdigest())


if __name__ == "__main__":
    unittest.main()
