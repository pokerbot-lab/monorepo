import unittest

import torch

from .network import PokerNetwork, ValueNetwork, batch_boundaries, batch_observations, boundary_mask
from .proto.lab_pb2 import Observation


def reference_batch(records, device):
    """Independent reference: collate one observation at a time."""
    rows = [Observation.FromString(raw) for raw in records]
    n = len(rows)
    length = max(len(row.history) // 6 for row in rows)
    cards = torch.empty((n, 7), dtype=torch.long)
    g = torch.empty((n, 32), dtype=torch.float32)
    events = torch.zeros((n, length, 6), dtype=torch.long)
    padding = torch.ones((n, length), dtype=torch.bool)
    legal = torch.empty((n, 6), dtype=torch.bool)
    for i, row in enumerate(rows):
        if len(row.cards) != 7 or len(row.globals) != 32 or len(row.history) % 6 or not 0 < row.legal < 64:
            raise ValueError("unsupported observation layout")
        cards[i] = torch.tensor(row.cards, dtype=torch.long)
        g[i] = torch.tensor(row.globals, dtype=torch.float32)
        legal[i] = torch.tensor([(row.legal >> j) & 1 for j in range(6)])
        size = len(row.history) // 6
        if size:
            events[i, :size] = torch.tensor(row.history, dtype=torch.long).reshape(size, 6)
            padding[i, :size] = False
    return tuple(x.to(device) for x in (cards, g, events, padding, legal))


class NetworkTest(unittest.TestCase):
    def test_batch_collation_matches_per_row_reference(self):
        g = [2**31 - 1, -2**31, *range(30)]
        rows = [
            Observation(cards=[1, 52, 0, 0, 0, 0, 0], globals=g, legal=1),
            Observation(cards=list(range(2, 9)), globals=g[::-1], legal=0b100011,
                        history=[0, 1, 2, 3, 4, 5, 1, 2, 3, 2**31 - 1, 7, -2**31]),
            Observation(cards=list(range(11, 18)), globals=g, legal=0b010100,
                        history=[0, 2, 3, 240, 100, 420]),
        ]
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            for inputs in ([rows[0]], [rows[0], rows[0]], [rows[2], *rows, rows[1]]):
                records = [row.SerializeToString() for row in inputs]
                with self.subTest(device=device, n=len(inputs)):
                    for actual, expected in zip(batch_observations(records, device),
                                                reference_batch(records, device), strict=True):
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)

    def test_batch_collation_rejects_malformed_rows(self):
        good = dict(cards=[0] * 7, globals=[0] * 32, legal=1)
        for invalid in ({"cards": [0] * 6}, {"globals": [0] * 31},
                        {"history": [0] * 7}, {"legal": 0}, {"legal": 64}):
            row = Observation(**(good | invalid)).SerializeToString()
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "observation layout"):
                batch_observations([row], "cpu")

    def test_prediction_is_stable_under_batch_padding(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = PokerNetwork(width=32, blocks=1).eval()
        dev = torch.device("cpu")
        g = [0] * 32
        g[7] = 20
        first = Observation(cards=[1, 22, 0, 0, 0, 0, 0], globals=g, legal=0b000111)
        second = Observation(
            cards=[5, 11, 35, 20, 17, 0, 0], globals=g, legal=0b100011,
            history=[0, 2, 0, 40, 40, 70, 1, 1, 0, 40, 30, 100],
        )
        row = first.SerializeToString()
        with torch.inference_mode():
            only = model(*batch_observations([row], dev))[0]
            mixed = model(*batch_observations([row, second.SerializeToString()], dev))[0]
        torch.testing.assert_close(only, mixed, atol=5e-6, rtol=5e-6)

    def test_boundary_model_starts_from_masked_chip_share(self):
        g = [0] * 32
        g[1], g[7], g[15] = 2, 20, 1500
        g[16:24] = [990, 10, 10, 3, 480, 20, 20, 3]
        obs = Observation(cards=[0] * 7, globals=g)
        data = batch_boundaries([obs.SerializeToString()], "cpu")
        logits = ValueNetwork(32, 1)(data)
        p = logits.masked_fill(~boundary_mask(data), -1e9).softmax(dim=1)
        torch.testing.assert_close(p, torch.tensor([[2 / 3, 1 / 3, 0]]))
        obs.cards[0] = 1
        with self.assertRaisesRegex(ValueError, "public fresh-hand boundary"):
            batch_boundaries([obs.SerializeToString()], "cpu")


if __name__ == "__main__":
    unittest.main()
