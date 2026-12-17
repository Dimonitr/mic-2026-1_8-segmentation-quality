"""Tests for intensity-fit features, shape priors and their leakage-free fold handling."""

from __future__ import annotations

import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from segqual import shape_prior  # noqa: E402
from segqual.intensity_fit import image_channels, intensity_fit_features  # noqa: E402
from segqual.shape_prior import (  # noqa: E402
    PriorContext,
    fit_vesicle_prior,
    layout_prior_features,
    layout_stats,
    fit_layout_prior,
    vesicle_prior_features,
    vesicle_stats,
)


def _spheres(shape=(24, 64, 64), centers=((12, 16, 16), (12, 44, 40)), r=6):
    zz, yy, xx = np.mgrid[: shape[0], : shape[1], : shape[2]]
    m = np.zeros(shape, bool)
    for c in centers:
        m |= (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 <= r * r
    return m


class TestIntensityFit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.truth = _spheres()
        self.img = (self.truth * 1.0 + rng.normal(0, 0.3, self.truth.shape)).astype(np.float32)
        self.ch = image_channels(self.img, "cryoet")

    def test_true_mask_beats_random_and_eroded(self):
        rng = np.random.default_rng(1)
        rand = rng.random(self.truth.shape) < self.truth.mean()
        from scipy import ndimage as ndi

        eroded = ndi.binary_erosion(self.truth, iterations=2)
        f_true = intensity_fit_features(self.ch, self.truth, "cryoet", 2)
        f_rand = intensity_fit_features(self.ch, rand, "cryoet", 2)
        f_ero = intensity_fit_features(self.ch, eroded, "cryoet", 2)
        for k in ("nmi_int", "xmi_joint", "js_int"):
            self.assertGreater(f_true[k], f_rand[k], k)
        self.assertGreater(f_true["nmi_int"], f_ero["nmi_int"])
        self.assertLess(abs(f_rand["xmi_joint"]), 0.01)  # cross-fitting: no gain from a random mask

    def test_monotonic_intensity_invariance(self):
        ch2 = image_channels(np.exp(self.img), "cryoet")
        a = intensity_fit_features(self.ch, self.truth, "cryoet", 2)["mi_int"]
        b = intensity_fit_features(ch2, self.truth, "cryoet", 2)["mi_int"]
        self.assertAlmostEqual(a, b, places=6)

    def test_empty_mask(self):
        f = intensity_fit_features(self.ch, np.zeros_like(self.truth), "cryoet", 2)
        self.assertEqual(f["mi_int"], 0.0)
        self.assertTrue(all(np.isfinite(v) for v in f.values()))


class TestVesiclePrior(unittest.TestCase):
    def test_stats_and_features(self):
        gt = _spheres()
        s = vesicle_stats(gt)
        self.assertEqual(len(s["V"]), 2)
        self.assertTrue(np.allclose(s["dxy"], 12.0, atol=0.5))  # 113-voxel cross-section of r=6 spheres
        prior = fit_vesicle_prior([s])
        specks = gt.copy()
        specks[::4, ::8, ::8] = True  # add one-voxel specks
        f_gt = vesicle_prior_features(s, prior)
        f_sp = vesicle_prior_features(vesicle_stats(specks), prior)
        self.assertGreater(f_gt["sp_pass_frac_comp"], f_sp["sp_pass_frac_comp"])
        self.assertGreater(f_gt["sp_neg_small_log"], f_sp["sp_neg_small_log"])  # specks = undersized comps
        from scipy import ndimage as ndi

        dil = vesicle_prior_features(vesicle_stats(ndi.binary_dilation(gt, iterations=2)), prior)
        self.assertGreater(f_gt["sp_neg_dxy_w1"], dil["sp_neg_dxy_w1"])  # dilation shifts the diameters
        self.assertGreater(f_gt["sp_neg_dxy_logratio"], dil["sp_neg_dxy_logratio"])
        empty = vesicle_prior_features(vesicle_stats(np.zeros_like(gt)), prior)
        self.assertEqual(empty["sp_pass_frac_comp"], 0.0)


class TestLayoutPrior(unittest.TestCase):
    def _layout(self, crack=False):
        m = np.full((64, 96), 4, np.uint8)  # vacuum
        m[10:20, 30:60] = 1  # GIS above
        m[20:50, 30:60] = 2  # lamella
        if crack:
            m[30:34, 40:44] = 3
        return m

    def test_layout_features_prefer_gt_like(self):
        prior = fit_layout_prior([layout_stats(self._layout()), layout_stats(self._layout(True))])
        good = layout_prior_features(layout_stats(self._layout()), prior)
        bad_m = self._layout()
        bad_m[0:10, 0:20] = 2  # stray lamella fragment far from the lamella, in the wrong rows
        bad = layout_prior_features(layout_stats(bad_m), prior)
        self.assertGreater(good["lp_neg_profile_l1"], bad["lp_neg_profile_l1"])
        self.assertGreater(good["lp_neg_ncc_z"], bad["lp_neg_ncc_z"])


class TestPriorContextNoLeak(unittest.TestCase):
    """The prior of a row must exclude the held-out groups and the row's own GT."""

    def test_exclusions(self):
        seen = []

        def spy_fit(stats):
            seen.append(sorted(s["id"] for s in stats))
            return {"ids": sorted(s["id"] for s in stats)}

        def spy_feat(s, prior):
            return {k: float(len(prior["ids"])) for k in shape_prior.VESICLE_PRIOR_FEATURES}

        cand = {(f"v{i}", "c"): {"id": f"cand{i}"} for i in range(4)}
        gtst = {f"v{i}": {"id": f"v{i}"} for i in range(3)}  # v3 is unlabeled
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.pkl"
            with open(p, "wb") as fh:
                pickle.dump({"dataset": "cryoet", "cand": cand, "gt": gtst}, fh)
            ctx = PriorContext("cryoet", [p])
            old_fit, old_feat = shape_prior.FIT_FN["cryoet"], shape_prior.FEAT_FN["cryoet"]
            shape_prior.FIT_FN["cryoet"], shape_prior.FEAT_FN["cryoet"] = spy_fit, spy_feat
            try:
                df = pd.DataFrame({"sample_id": ["v0", "v1", "v2", "v3"], "candidate": ["c"] * 4,
                                   "gt_dice": [0.9, 0.8, 0.7, np.nan]})
                out = ctx.add(df, held_out={"v2"})
            finally:
                shape_prior.FIT_FN["cryoet"], shape_prior.FEAT_FN["cryoet"] = old_fit, old_feat
        # v0: excludes v2 (held out) and v0 (own) -> [v1]; v1 -> [v0]; v2 -> [v0, v1]; v3 (unlabeled) -> [v0, v1]
        self.assertEqual(out["sp_pass_frac_comp"].tolist(), [1.0, 1.0, 2.0, 2.0])
        self.assertTrue(all("v2" not in ids for ids in seen))


if __name__ == "__main__":
    unittest.main()
