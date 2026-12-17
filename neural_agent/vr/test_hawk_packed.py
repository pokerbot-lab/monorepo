import io
import unittest

import torch

from ..proto.lab_pb2 import Observation
from .hawk_daemon import packed_inputs
from .observations import collate
from .test_hawk_v25 import observation


class PackedInputsTest(unittest.TestCase):
    def test_empty_history_and_high_slots(self):
        for actions, steps in ((6, 0), (10, 0), (10, 2)):
            with self.subTest(actions=actions, steps=steps):
                rows = []
                for rank in (2, 3, 4):
                    o = Observation.FromString(observation(rank))
                    if actions == 10:
                        o.globals.extend([0, 53, 50, 95])
                        o.legal |= 896
                    if rank == 3 and steps:
                        o.history.extend([1, 2, 0, 50, 40, 70, 2, 1, 0, 50, 30, 100])
                    rows.append(o.SerializeToString())
                x = collate(rows, "cpu")
                data = b"".join(x[i].numpy().tobytes() for i in (0, 2, 1, 3, 4))
                job = dict(n=3, t=steps, a=actions, bytes=len(data))
                stream = io.BytesIO(data+b"next")
                got = packed_inputs(stream, job, "cpu")
                for expected, actual in zip(x, got, strict=True):
                    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                self.assertEqual(stream.read(), b"next")
                with self.assertRaises(EOFError):
                    packed_inputs(io.BytesIO(data[:-1]), job, "cpu")
                with self.assertRaises(ValueError):
                    packed_inputs(io.BytesIO(data), dict(job, bytes=0), "cpu")
