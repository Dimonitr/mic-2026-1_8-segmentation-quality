"""Unit tests for Phase 3 review queue prioritization and uncertainty visualizations."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from segqual.consensus import run_consensus_baselines
from segqual.dino_features import save_npz_fast, score_candidates_from_patch_features
from segqual.fusion import build_review_queue
from segqual.image_morph import compute_image_morph_features
from visualize_uncertainty import (
    render_3d_z_montage,
    render_gt_inspection_figure,
    render_uncertainty_calibration_plot,
    render_unlabeled_inspection_figure,
)


class TestVisualizationRendering(unittest.TestCase):
    def test_gt_unlabeled_montage_and_calibration_plots(self) -> None:
        rng = np.random.default_rng(17)
        h, w = 64, 64
        raw = rng.normal(100.0, 20.0, size=(h, w)).astype(np.float32)

        gt_mc = np.zeros((h, w), dtype=np.uint8)
        gt_mc[12:52, 12:52] = 2
        gt_mc[12:20, 12:52] = 1
        gt_mc[28:34, 28:34] = 3
        gt_mc[:, 56:] = 4

        top1_mc = gt_mc.copy()
        top1_mc[28:34, 28:34] = 2
        maj_mc = np.roll(gt_mc, shift=2, axis=0)
        ent = np.clip(rng.random((h, w)).astype(np.float32) * 0.6, 0.0, 1.0)
        ent[26:36, 26:36] = 0.95
        rca = np.clip(rng.random((h, w)).astype(np.float32) * 0.5, 0.0, 1.0)
        fused = (0.8 * ent + 0.2 * rca).astype(np.float32)

        gt_bin = np.zeros((h, w), dtype=np.uint8)
        gt_bin[20:44, 20:44] = 1
        top1_bin = gt_bin.copy()
        maj_bin = np.roll(gt_bin, shift=3, axis=1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. 2D multiclass GT inspection (2x4 with DINO RCA)
            p_mc = tmp_dir / "gt_mc.png"
            render_gt_inspection_figure(
                out_path=p_mc,
                title="Test Multiclass GT",
                raw_2d=raw,
                gt_2d=gt_mc,
                top1_2d=top1_mc,
                majority_2d=maj_mc,
                entropy_2d=ent,
                is_multiclass=True,
                rca_2d=rca,
                fused_2d=fused,
                dpi=90,
            )
            self.assertTrue(p_mc.is_file() and p_mc.stat().st_size > 1000)

            # 2. Binary GT inspection (2x3 without DINO RCA)
            p_bin = tmp_dir / "gt_bin.png"
            render_gt_inspection_figure(
                out_path=p_bin,
                title="Test Binary GT",
                raw_2d=raw,
                gt_2d=gt_bin,
                top1_2d=top1_bin,
                majority_2d=maj_bin,
                entropy_2d=ent,
                is_multiclass=False,
                rca_2d=None,
                fused_2d=None,
                dpi=90,
            )
            self.assertTrue(p_bin.is_file() and p_bin.stat().st_size > 1000)

            # 3. Unlabeled inspection
            p_unl = tmp_dir / "unlabeled.png"
            render_unlabeled_inspection_figure(
                out_path=p_unl,
                title="Test Unlabeled",
                raw_2d=raw,
                top1_2d=top1_bin,
                entropy_2d=ent,
                is_multiclass=False,
                fused_2d=fused,
                dpi=90,
            )
            self.assertTrue(p_unl.is_file() and p_unl.stat().st_size > 1000)

            # 4. 3D Z-montage
            p_mon = tmp_dir / "montage.png"
            render_3d_z_montage(
                out_path=p_mon,
                title="Test 3D Montage",
                raw_slices=[raw, raw, raw],
                z_labels=[10, 20, 30],
                total_z=40,
                unc_slices=[fused, fused, fused],
                top1_slices=[top1_bin, top1_bin, top1_bin],
                majority_slices=[maj_bin, maj_bin, maj_bin],
                gt_slices=[gt_bin, gt_bin, gt_bin],
                dpi=90,
            )
            self.assertTrue(p_mon.is_file() and p_mon.stat().st_size > 1000)

            # 5. Calibration plot
            p_cal = tmp_dir / "cal.png"
            edges = np.linspace(0.0, 1.0, 11)
            counts = np.array([1000, 500, 300, 200, 150, 100, 80, 60, 40, 20], dtype=np.int64)
            errs = np.array([10, 20, 40, 50, 60, 55, 50, 42, 32, 18], dtype=np.int64)
            render_uncertainty_calibration_plot(
                out_path=p_cal,
                dataset_name="cryofib",
                bin_edges=edges,
                ent_counts=counts,
                ent_errs=errs,
                fused_counts=counts,
                fused_errs=errs,
                dpi=90,
            )
            self.assertTrue(p_cal.is_file() and p_cal.stat().st_size > 1000)


class TestReviewQueue(unittest.TestCase):
    def test_review_queue_ordering_and_no_gt_leakage(self) -> None:
        rows = []
        sample_specs = [
            ("s_low", 0.02, 0.01, 0.05, 0.99),
            ("s_mid1", 0.15, 0.10, 0.15, 0.90),
            ("s_mid2", 0.18, 0.12, 0.18, 0.88),
            ("s_mid3", 0.22, 0.14, 0.20, 0.85),
            ("s_high", 0.55, 0.45, 0.40, 0.50),
        ]
        for sid, dis, ent, rca, gd in sample_specs:
            for cand, sc in (("A", 0.8), ("B", 0.4)):
                rows.append(
                    {
                        "dataset": "cryoet",
                        "sample_id": sid,
                        "batch_id": "",
                        "candidate": cand,
                        "zs_balanced_all": sc,
                        "disagreement_score": dis,
                        "mean_fg_entropy": ent,
                        "fg_volume_cv": 0.05,
                        "mean_rca_residual_score": rca,
                        "gt_dice": gd if cand == "A" else gd - 0.1,
                    }
                )
        df = pd.DataFrame(rows)
        q1 = build_review_queue(df, score_col="zs_balanced_all")
        self.assertEqual(q1.iloc[0]["sample_id"], "s_high")
        self.assertEqual(q1.iloc[0]["priority_tier"], "HIGH")
        self.assertEqual(q1.iloc[-1]["sample_id"], "s_low")
        self.assertEqual(q1.iloc[-1]["priority_tier"], "LOW")

        # Mutate gt_dice -> review queue priority_rank & score must remain strictly identical.
        df_flipped = df.copy()
        df_flipped["gt_dice"] = 1.0 - df_flipped["gt_dice"]
        q2 = build_review_queue(df_flipped, score_col="zs_balanced_all")
        self.assertEqual(list(q1["sample_id"]), list(q2["sample_id"]))
        self.assertTrue(
            np.allclose(q1["review_priority_score"].to_numpy(), q2["review_priority_score"].to_numpy())
        )


class TestConcurrencyAndGPU(unittest.TestCase):
    def test_threaded_image_morph_and_fast_npz(self) -> None:
        rng = np.random.default_rng(2026)
        raw = rng.normal(50.0, 10.0, size=(8, 48, 48)).astype(np.float32)
        preds = {
            f"m{i}": (rng.random((8, 48, 48)) > (0.4 + 0.05 * i)).astype(np.uint8)
            for i in range(4)
        }
        z_idx = np.array([1, 3, 5, 7], dtype=int)
        res_seq = compute_image_morph_features(
            raw[z_idx], preds, is_multiclass=False, num_classes=2, z_indices=z_idx, num_workers=1
        )
        res_thr = compute_image_morph_features(
            raw[z_idx], preds, is_multiclass=False, num_classes=2, z_indices=z_idx, num_workers=4
        )
        for name in preds:
            for k in res_seq[name]:
                self.assertAlmostEqual(res_seq[name][k], res_thr[name][k], places=6)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fast.npz"
            arr = rng.integers(0, 255, size=(8, 32, 32), dtype=np.uint8)
            save_npz_fast(p, {"entropy_u8": arr}, compress_level=1)
            with np.load(p) as loaded:
                self.assertTrue(np.array_equal(loaded["entropy_u8"], arr))

    def test_cuda_equivalence_when_available(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        rng = np.random.default_rng(99)
        raw = rng.normal(100.0, 15.0, size=(12, 32, 32)).astype(np.float32)
        preds_bin = {
            f"p{i}": (rng.random((12, 32, 32)) > (0.5 + 0.05 * i)).astype(np.uint8)
            for i in range(4)
        }

        c_cpu = run_consensus_baselines(preds_bin, is_multiclass=False, num_classes=2, device="cpu")
        c_gpu = run_consensus_baselines(preds_bin, is_multiclass=False, num_classes=2, device="cuda")
        for m in c_cpu.method_scores:
            for k in c_cpu.method_scores[m]:
                self.assertAlmostEqual(c_cpu.method_scores[m][k], c_gpu.method_scores[m][k], places=5)
        self.assertTrue(np.array_equal(c_cpu.majority_mask, c_gpu.majority_mask))
        self.assertTrue(np.array_equal(c_cpu.staple_mask, c_gpu.staple_mask))
        self.assertTrue(np.allclose(c_cpu.entropy_map, c_gpu.entropy_map, atol=1e-5))

        z_idx = np.array([2, 5, 8], dtype=int)
        m_cpu = compute_image_morph_features(
            raw[z_idx], preds_bin, is_multiclass=False, num_classes=2, z_indices=z_idx, device="cpu"
        )
        m_gpu = compute_image_morph_features(
            raw[z_idx], preds_bin, is_multiclass=False, num_classes=2, z_indices=z_idx, device="cuda"
        )
        for cand in preds_bin:
            for k in m_cpu[cand]:
                self.assertAlmostEqual(m_cpu[cand][k], m_gpu[cand][k], places=4)

        feats = rng.normal(size=(3, 12, 12, 16)).astype(np.float32)
        preds_sl = {k: v[z_idx] for k, v in preds_bin.items()}
        d_cpu = score_candidates_from_patch_features(
            feats, preds_sl, is_multiclass=False, num_classes=2, device="cpu"
        )
        d_gpu = score_candidates_from_patch_features(
            feats, preds_sl, is_multiclass=False, num_classes=2, device="cuda"
        )
        for cand in preds_bin:
            for k in d_cpu.candidate_scores[cand]:
                self.assertAlmostEqual(
                    d_cpu.candidate_scores[cand][k], d_gpu.candidate_scores[cand][k], places=4
                )
        self.assertTrue(np.allclose(d_cpu.mean_rca_residual, d_gpu.mean_rca_residual, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
