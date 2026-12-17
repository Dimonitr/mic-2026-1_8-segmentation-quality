"""Unit tests for evaluation metrics and classical single-mask image/shape features."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from segqual.image_morph import compute_image_morph_features  # noqa: E402
from segqual.metrics import (  # noqa: E402
    compute_gt_scores,
    compute_ranking_metrics,
    compute_spatial_error_metrics,
    dice_binary,
    iou_binary,
    multiclass_dice,
)


class TestMetrics(unittest.TestCase):
    def test_binary_dice_and_iou_edge_cases(self) -> None:
        empty = np.zeros((8, 8), dtype=np.uint8)
        full = np.ones((8, 8), dtype=np.uint8)
        self.assertEqual(dice_binary(empty, empty), 1.0)
        self.assertEqual(iou_binary(empty, empty), 1.0)
        self.assertEqual(dice_binary(empty, full), 0.0)
        self.assertEqual(iou_binary(empty, full), 0.0)

        a = np.zeros((4, 4), dtype=np.uint8)
        b = np.zeros((4, 4), dtype=np.uint8)
        a[:2, :2] = 1  # 4 pixels
        b[:2, :3] = 1  # 6 pixels, overlap 4
        self.assertAlmostEqual(dice_binary(a, b), 8.0 / 10.0)
        self.assertAlmostEqual(iou_binary(a, b), 4.0 / 6.0)

    def test_multiclass_dice_present_classes_only(self) -> None:
        gt = np.zeros((4, 4), dtype=np.uint8)
        gt[0, :] = 1
        gt[1, :] = 2
        pred = gt.copy()
        macro, per_cls = multiclass_dice(pred, gt, num_classes=5, ignore_background=True)
        self.assertAlmostEqual(macro, 1.0)
        self.assertAlmostEqual(per_cls[1], 1.0)
        self.assertAlmostEqual(per_cls[2], 1.0)
        self.assertTrue(np.isnan(per_cls[3]))
        self.assertTrue(np.isnan(per_cls[4]))

        # Both masks background-only -> macro foreground Dice is 1.0
        bg = np.zeros((4, 4), dtype=np.uint8)
        macro_bg, _ = multiclass_dice(bg, bg, num_classes=5, ignore_background=True)
        self.assertEqual(macro_bg, 1.0)

    def test_ranking_metrics(self) -> None:
        gt_scores = {"A": 0.9, "B": 0.7, "C": 0.4, "D": 0.2}
        pred_scores = {"A": 0.95, "B": 0.80, "C": 0.30, "D": 0.10}
        res = compute_ranking_metrics(pred_scores, gt_scores, gt_slot="A")
        self.assertAlmostEqual(res["spearman_rho"], 1.0)
        self.assertAlmostEqual(res["kendall_tau"], 1.0)
        self.assertEqual(res["top1_hit"], 1.0)
        self.assertEqual(res["mrr"], 1.0)
        self.assertAlmostEqual(res["dice_gap"], 0.0)

        # Target ranked 3rd
        pred_bad = {"A": 0.3, "B": 0.9, "C": 0.8, "D": 0.1}
        res_bad = compute_ranking_metrics(pred_bad, gt_scores, gt_slot="A")
        self.assertEqual(res_bad["top1_hit"], 0.0)
        self.assertAlmostEqual(res_bad["mrr"], 1.0 / 3.0)
        self.assertAlmostEqual(res_bad["dice_gap"], 0.2)

    def test_spatial_error_metrics(self) -> None:
        unc = np.array([[0.1, 0.2, 0.8, 0.9]], dtype=np.float32)
        err = np.array([[0, 0, 1, 1]], dtype=np.uint8)
        res = compute_spatial_error_metrics(unc, err)
        self.assertAlmostEqual(res["auroc"], 1.0)
        self.assertAlmostEqual(res["ap"], 1.0)

        # Constant error mask -> NaN
        res_const = compute_spatial_error_metrics(unc, np.zeros_like(err))
        self.assertTrue(np.isnan(res_const["auroc"]))
        self.assertTrue(np.isnan(res_const["ap"]))


class TestImageMorph(unittest.TestCase):
    def test_2d_multiclass_alignment_and_topology(self) -> None:
        h, w = 96, 96
        raw = np.full((h, w), 20.0, dtype=np.float32)
        gt = np.zeros((h, w), dtype=np.uint8)
        gt[20:76, 16:80] = 2  # Lamella
        gt[20:32, 16:80] = 1  # GIS
        gt[42:52, 38:52] = 3  # Crack inside lamella
        gt[:, 82:] = 4        # Vacuum

        raw[gt == 2] = 130.0
        raw[gt == 1] = 200.0
        raw[gt == 3] = 45.0
        raw[gt == 4] = 10.0

        # Bad candidate: shifted + speckled + floating crack in vacuum + floating GIS
        bad = np.roll(gt, shift=8, axis=0)
        bad[5:7, 5:7] = 2
        bad[8:10, 8:10] = 1
        bad[70:76, 85:92] = 3  # Floating crack inside vacuum
        bad[82:85, 2:5] = 1    # Floating GIS far from lamella

        feats = compute_image_morph_features(
            raw_slices=raw,
            preds_dict={"clean": gt, "bad": bad},
            is_multiclass=True,
            num_classes=5,
        )
        c, b = feats["clean"], feats["bad"]
        self.assertGreater(c["boundary_grad_contrast"], b["boundary_grad_contrast"])
        self.assertGreater(c["region_intensity_r2"], b["region_intensity_r2"])
        self.assertGreater(c["neg_speckle_count_log"], b["neg_speckle_count_log"])
        self.assertGreater(c["neg_speckle_area_frac"], b["neg_speckle_area_frac"])
        self.assertGreater(c["morph_stability"], b["morph_stability"])
        self.assertGreater(c["topology_valid"], b["topology_valid"])
        self.assertGreater(c["lamella_largest_cc_frac"], b["lamella_largest_cc_frac"])

    def test_3d_binary_sphere_vs_flicker_speckles(self) -> None:
        zz, yy, xx = np.ogrid[:24, :48, :48]
        dist2 = (zz - 12) ** 2 + (yy - 24) ** 2 + (xx - 24) ** 2
        sphere = (dist2 <= 8**2).astype(np.uint8)

        raw = np.zeros((24, 48, 48), dtype=np.float32)
        raw[sphere > 0] = 100.0

        bad = sphere.copy()
        # Introduce Z-flicker by zeroing every even Z slice + tiny speckles
        bad[::2] = 0
        bad[2, 2:4, 2:4] = 1
        bad[5, 40:42, 40:42] = 1

        z_idx = np.array([4, 8, 12, 16, 20], dtype=int)
        feats = compute_image_morph_features(
            raw_slices=raw[z_idx],
            preds_dict={"clean": sphere, "bad": bad},
            is_multiclass=False,
            num_classes=2,
            z_indices=z_idx,
        )
        c, b = feats["clean"], feats["bad"]
        self.assertGreater(c["z_slice_continuity"], b["z_slice_continuity"])
        self.assertGreater(c["neg_surface_vol_ratio"], b["neg_surface_vol_ratio"])
        self.assertGreater(c["neg_speckle_area_frac"], b["neg_speckle_area_frac"])
        self.assertGreater(c["region_intensity_r2"], b["region_intensity_r2"])


class ConsensusReferenceTest(unittest.TestCase):
    """Mean pairwise Dice (comparison-only baseline): chunked counts = whole-array counts."""

    def test_binary_and_multiclass(self):
        import numpy as np
        from segqual.metrics import mean_pairwise_dice, pairwise_overlap_counts

        a = np.zeros((4, 4), np.uint8); a[:2] = 1
        b = a.copy(); b[0, :2] = 0
        c = np.zeros_like(a)
        d = mean_pairwise_dice(*pairwise_overlap_counts([a, b, c], 2))
        dab = 2 * 6 / (8 + 6)
        np.testing.assert_allclose(d, [(dab + 0) / 2, (dab + 0) / 2, 0.0])

        rng = np.random.default_rng(0)
        masks = [rng.integers(0, 5, (6, 8, 8)).astype(np.uint8) for _ in range(4)]
        full = mean_pairwise_dice(*pairwise_overlap_counts(masks, 5))
        parts = [pairwise_overlap_counts([m[z:z + 2] for m in masks], 5) for z in range(0, 6, 2)]
        chunked = mean_pairwise_dice(sum(p[0] for p in parts), sum(p[1] for p in parts))
        np.testing.assert_allclose(full, chunked)


if __name__ == "__main__":
    unittest.main()
