import unittest

import numpy as np

from .hu_weight_pilot import Observation, general_metrics, start_id


class HUWeightTest(unittest.TestCase):
    def test_same_opening_stays_together_across_private_hands_and_empty_seats(self):
        def opening(opponent,cards):
            g=[0]*32
            g[1:5]=[2,18,3,14]
            g[7],g[12],g[13],g[14]=30,0,0,opponent
            g[16:18]=[485,15]
            g[16+4*opponent:18+4*opponent]=[970,30]
            return Observation(globals=g,cards=cards)
        first=opening(1,[2,7])
        mirror=opening(2,[11,13])
        self.assertEqual(start_id(first),start_id(mirror))
        # Stack transfers change the public opening even if total chips stay constant.
        mirror.globals[16]+=100
        mirror.globals[24]-=100
        self.assertNotEqual(start_id(first),start_id(mirror))

    def test_general_error_is_row_weighted_with_public_start_clusters(self):
        m=general_metrics(np.ones(4),np.array([2.,2.,2.,0.]),np.array([1,1,1,2]))
        self.assertEqual((m["rows"],m["public_starts"],m["delta"]),(4,2,.5))
        self.assertLess(m["public_ci95"][0],0)
        self.assertGreater(m["public_ci95"][1],.5)
