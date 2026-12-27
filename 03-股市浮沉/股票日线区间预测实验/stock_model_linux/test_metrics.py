"""Small checks of the grading rules, calibration rank, and scale invariance."""
import unittest
import numpy as np
import pandas as pd
from train import FEATURE_COLUMNS, evaluate, calibration_q, features


class MetricChecks(unittest.TestCase):
    def test_coverage_requires_both_endpoints(self):
        y = np.tile([10., 12.], (10, 1))
        pred = y.copy()
        pred[:2] = [10.1, 11.9]  # Correct midpoint but incomplete daily interval.
        m = evaluate(y, pred)
        self.assertEqual(m['MAE'], 0)
        self.assertEqual(m['PICP_percent'], 80)
        self.assertEqual(m['Score'], 0)

    def test_conformal_rank(self):
        y = np.column_stack((-np.arange(1., 90.), np.arange(1., 90.)))
        self.assertEqual(calibration_q(y, np.zeros(89), np.ones(89), .95), 86)

    def test_midpoint_width_metrics(self):
        m = evaluate(np.array([[10., 14.]]), np.array([[9., 17.]]))
        self.assertAlmostEqual(m['MAE'], 1)
        self.assertAlmostEqual(m['MAPE_percent'], 100/12)
        self.assertAlmostEqual(m['WSMAPE_percent'], 200*4/12)
        self.assertEqual(m['PICP_percent'], 100)

    def test_features_scale_invariance(self):
        values = np.tile([10., 12., 9., 11.], 9)[None, :]
        x, c, scales, _ = features(pd.DataFrame(values, columns=FEATURE_COLUMNS))
        xx, cc, ss, _ = features(pd.DataFrame(values*7, columns=FEATURE_COLUMNS))
        np.testing.assert_allclose(x, xx)
        np.testing.assert_allclose(cc, c*7)
        for key in scales:
            np.testing.assert_allclose(ss[key], scales[key]*7)


if __name__ == '__main__':
    unittest.main()
