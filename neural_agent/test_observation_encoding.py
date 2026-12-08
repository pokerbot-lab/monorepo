import unittest

import torch

from .network import PokerNetwork, batch_observations
from .proto.lab_pb2 import Observation


class ObservationEncodingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(831)
        self.device = torch.device("cpu")
        self.model = PokerNetwork(32, 1).eval()

    def capture(self, name):
        result = []
        hook = getattr(self.model, name).register_forward_pre_hook(
            lambda _layer, args: result.append(args[0].detach().clone())
        )
        self.addCleanup(hook.remove)
        return result

    @staticmethod
    def serialized(cards, globals_=None, history=(), legal=0b111):
        g = [0] * 32 if globals_ is None else globals_
        return Observation(cards=cards, globals=g, history=history, legal=legal).SerializeToString()

    def test_all_card_ids_use_the_same_rank_suit_order_as_go(self):
        actual_rank, actual_suit = self.capture("rank"), self.capture("suit")
        rows = [
            self.serialized([i, i % 52 + 1, 0, 0, 0, 0, 0])
            for i in range(1, 53)
        ]
        with torch.no_grad():
            self.model(*batch_observations(rows, self.device))
        torch.testing.assert_close(actual_rank[0][:, 0], torch.arange(1, 14).repeat(4))
        torch.testing.assert_close(actual_suit[0][:, 0], torch.arange(1, 5).repeat_interleave(13))
        self.assertTrue((actual_rank[0][:, 2:] == 0).all())
        self.assertTrue((actual_suit[0][:, 2:] == 0).all())

    def test_blind_relative_inputs_are_in_big_blinds_and_not_sb_or_pot(self):
        actual_global, actual_event = self.capture("global_token"), self.capture("event_amount")
        indices = [8, 9, 10, 11, 16, 20, 24, 17, 21, 25]
        amounts = [100, 20, 60, 30, 600, 400, 500, 40, 20, 40]
        rows, gs = [], []
        for k in (1, 2):
            g = [0] * 32
            g[6], g[7], g[1] = 10*k, 20*k, 3
            for i, n in zip(indices, amounts):
                g[i] = n*k
            gs.append(g)
            rows.append(self.serialized([12, 13, 0, 0, 0, 0, 0], g, [1, 2, 0, 60*k, 50*k, 100*k]))
        with torch.no_grad():
            self.model(*batch_observations(rows, self.device))
        feature = actual_global[0]
        torch.testing.assert_close(feature[:, :32], torch.tensor(gs).float().log1p()/5)
        torch.testing.assert_close(feature[:, 32:38], torch.tensor([[1, 1, 1, 0, 0, 0]] * 2).float())
        expected = torch.tensor(amounts).float().div(20).log1p().repeat(2, 1)
        torch.testing.assert_close(feature[:, 38:], expected)
        torch.testing.assert_close(actual_event[0][:, 0], torch.tensor([[3., 2.5, 5.]] * 2).log1p())

    def test_padding_a_short_history_does_not_change_its_logits(self):
        first = self.serialized([4, 19, 0, 0, 0, 0, 0])
        second = self.serialized([7, 11, 13, 14, 52, 0, 0], history=[1, 1, 0, 20, 20, 60] * 12)
        with torch.no_grad():
            single = self.model(*batch_observations([first], self.device))[0]
            mixed = self.model(*batch_observations([first, second], self.device))[0]
        torch.testing.assert_close(single, mixed, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
