from transforms import *
import unittest


class Check(unittest.TestCase):
    def test_maps(self):
        x = np.random.default_rng(7).normal(size=(80, 384))
        y = x * 1.2 + 0.6
        for k, (a, b, r, q) in fit(x, y).items():
            q = I if q is None else q
            z = (x - a) @ q * r + b
            np.testing.assert_allclose((z - b) @ q.T / r + a, x, atol=1e-9)
            if k in ("translation_scale", "similarity"):
                np.testing.assert_allclose(z, y, atol=1e-7)

    def test_strength(self):
        x = np.random.default_rng(7).normal(size=(50, 384))
        for k, (a, b, r, q) in synthetic(x):
            t = (x - a) @ (I if q is None else q) * r + b
            strength = (
                abs(r - 1)
                if q is None and np.array_equal(a, b)
                else float(k.split("_")[1])
            )
            self.assertAlmostEqual(
                np.linalg.norm(t - x) / np.linalg.norm(x - a), strength, places=8
            )

    def test_fold(self):
        ids = np.repeat(np.arange(15), 18)
        fold = foldmap(ids)
        for i in range(5):
            self.assertEqual(sum(fold[e] == i for e in ids), 54)
