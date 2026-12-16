"""Unit tests for Phase 1 metrics and consensus baselines."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from segqual.consensus import run_consensus_baselines
from segqual.metrics import (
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


class TestConsensusBaselines(unittest.TestCase):
    def test_binary_consensus_and_staple_recovery(self) -> None:
        rng = np.random.default_rng(123)
        gt = np.zeros((16, 32, 32), dtype=np.uint8)
        gt[4:12, 8:24, 8:24] = 1

        def flip_mask(base: np.ndarray, p_fp: float, p_fn: float) -> np.ndarray:
            out = base.copy()
            bg = base == 0
            fg = base == 1
            out[bg] = (rng.random(np.count_nonzero(bg)) < p_fp).astype(np.uint8)
            out[fg] = (rng.random(np.count_nonzero(fg)) >= p_fn).astype(np.uint8)
            return out

        preds = {
            "m_good1": flip_mask(gt, 0.005, 0.02),
            "m_good2": flip_mask(gt, 0.005, 0.03),
            "m_mid": flip_mask(gt, 0.03, 0.15),
            "m_bad": flip_mask(gt, 0.15, 0.45),
        }

        res = run_consensus_baselines(preds, is_multiclass=False, num_classes=2)
        gt_scores = compute_gt_scores(preds, gt, is_multiclass=False)
        self.assertGreater(dice_binary(res.staple_mask, gt), 0.98)

        for method, scores in res.method_scores.items():
            ranked = compute_ranking_metrics(scores, gt_scores)
            self.assertGreater(ranked["spearman_rho"], 0.79, msg=f"{method} failed rank order")
            self.assertIn(ranked["selected_key"], ("m_good1", "m_good2"))
            self.assertLess(scores["m_bad"], scores["m_good1"])

    def test_binary_all_empty_masks(self) -> None:
        preds = {f"m{i}": np.zeros((8, 16, 16), dtype=np.uint8) for i in range(4)}
        res = run_consensus_baselines(preds, is_multiclass=False, num_classes=2)
        self.assertEqual(res.sample_metrics["mean_fg_entropy"], 0.0)
        for scores in res.method_scores.values():
            for val in scores.values():
                self.assertEqual(val, 1.0)

    def test_multiclass_consensus_and_staple_recovery(self) -> None:
        rng = np.random.default_rng(7)
        gt = np.zeros((64, 64), dtype=np.uint8)
        gt[10:54, 15:50] = 2  # lamella
        gt[40:54, 15:50] = 1  # GIS
        gt[20:26, 25:31] = 3  # crack
        gt[:, 55:] = 4        # vacuum

        def corrupt(base: np.ndarray, err_rate: float) -> np.ndarray:
            out = base.copy()
            mask = rng.random(base.shape) < err_rate
            out[mask] = rng.integers(0, 5, size=int(np.count_nonzero(mask)), dtype=np.uint8)
            return out

        preds = {
            "A": corrupt(gt, 0.01),
            "B": corrupt(gt, 0.02),
            "C": corrupt(gt, 0.12),
            "D": corrupt(gt, 0.35),
        }
        res = run_consensus_baselines(preds, is_multiclass=True, num_classes=5)
        macro_staple, _ = multiclass_dice(res.staple_mask, gt, num_classes=5)
        self.assertGreater(macro_staple, 0.98)
        for method, scores in res.method_scores.items():
            self.assertGreater(scores["A"], scores["C"], msg=f"{method}: A <= C")
            self.assertGreater(scores["B"], scores["D"], msg=f"{method}: B <= D")


if __name__ == "__main__":
    unittest.main()
