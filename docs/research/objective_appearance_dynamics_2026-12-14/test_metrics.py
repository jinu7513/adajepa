import unittest
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from metrics import q, measure, cos, verify, train_radius, decomp, geom, weights


class AuditTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(24)
        self.x, self.y = rng.normal(size=(2, 270, 384))
        self.d = self.y - self.x

    def compare(self, z, d, p):
        base = self.x, self.d, self.d
        return measure(base, (z, d, p), 1, False)[0]

    def test_translation(self):
        v = self.compare(self.x + 2, self.d, self.d)
        self.assertGreater(v["d_state"][0], 0)
        self.assertEqual(v["E_delta"][0], 0)

    def test_scale(self):
        mu = self.x.mean(0)
        v = self.compare(mu + 2 * (self.x - mu), 2 * self.d, self.d)
        for k, r in [("obs_cos", 1), ("E_delta", 1), ("R_delta", 2)]:
            np.testing.assert_allclose(v[k], r)

    def test_copy_and_perfect(self):
        np.testing.assert_allclose(self.compare(self.x, self.d, 0 * self.d)["Q"], 1)
        v = self.compare(self.x, self.d, self.d)
        np.testing.assert_allclose(v["Q"], 0)
        np.testing.assert_allclose(v["pred_cos"], 1)

    def test_degenerate(self):
        self.assertTrue(np.isnan(q(1, 1e-12)))
        self.assertTrue(np.isnan(cos(self.x, 0 * self.x)).all())

    def test_identity(self):
        x, y = self.x, self.y
        np.testing.assert_allclose(
            (2 * y - 3 * x) - (y - x), (2 * y - y) - (3 * x - x), atol=1e-12
        )
        decomp(np.stack([x, y]))

    def test_split(self):
        for s, c, e in [
            ("train", "redBlock", [1]),
            ("val", "default", [1]),
            ("train", "default", [2]),
        ]:
            with self.assertRaises(AssertionError):
                train_radius(s, c, self.x, e, [2])

    def test_physical_keys(self):
        ref = {
            k: np.arange(270)
            for k in [
                "episode",
                "transition",
                "physical_state",
                "physical_delta",
                "actions",
            ]
        }
        data = dict(
            **ref,
            z=self.x,
            next_z=self.y,
            observed_delta=self.d,
            predicted_delta=self.d,
        )
        verify(data, ref)
        for k in ref:
            with self.assertRaises(AssertionError):
                verify(data | {k: ref[k][::-1]}, ref)

    def test_bootstrap_ranks(self):
        a, b = self.x[:, :6], self.y[:, :6]
        r = geom(a, b)["spearman"]
        for i in (0, 1, 5):
            idx = np.repeat(
                np.arange(270), np.repeat(np.rint(weights[i] * 15).astype(int), 18)
            )
            self.assertAlmostEqual(
                r[i], spearmanr(pdist(a[idx]), pdist(b[idx])).statistic
            )
