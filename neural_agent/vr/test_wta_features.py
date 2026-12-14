import unittest

from .hawk_wta_train import FEATURES, FEATURES_VERSION, features


class WtaFeatureTest(unittest.TestCase):
    def test_reference_vector(self):
        """Locked against poker-core/value/net_test.go."""
        row = [500, 300, 700, 2, 3, 30, 1, 20, 30, 2, 5, 500]
        want = [
            0.2, 0.466666666667, 0.333333333333, 0.0, 0.0, 0.0, 1.0, 0.69314718056,
            0.333333333333, 0.895879734614, 0.814524134505, 0.0, 0.0, 0.0, 0.0,
            0.69314718056, 0.814524134505, 0.013333333333, 0.721788890048, 0.5,
            0.25, -0.25, 1.0, 0.2, 0.133333333333,
        ]
        got = features(row, 1, 1500)
        self.assertEqual(len(got), FEATURES)
        for i, (a, b) in enumerate(zip(got, want)):
            self.assertAlmostEqual(a, b, places=9, msg=f"feature {i}")

    def test_heads_up_button_is_small_blind(self):
        row = [700, 800, 0, 0, 0, 0, 1, 20, 20, 1, 1, 500]
        btn = features(row, 0, 1500)
        bb = features(row, 1, 1500)
        self.assertEqual(btn[3], 1)
        self.assertEqual(btn[4], 1)  # button
        self.assertEqual(btn[5], 1)  # small blind
        self.assertEqual(btn[6], 0)
        self.assertEqual((bb[4], bb[5], bb[6]), (0, 0, 1))
        self.assertEqual(btn[2], 0)  # empty third seat contributes nothing
        self.assertAlmostEqual(btn[24], 800 / 1500)  # S2 is empty in HU

    def test_version(self):
        self.assertEqual(FEATURES_VERSION, 3)


if __name__ == "__main__":
    unittest.main()
