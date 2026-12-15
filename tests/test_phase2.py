"""Unit tests for Phase 2 image alignment, morphology, DINOv2 scoring, and fusion."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from segqual.data_loader import select_informative_z_indices
from segqual.dino_features import (
    pool_mask_to_patch_grid,
    score_candidates_from_patch_features,
)
from segqual.fusion import (
    add_family_and_zeroshot_scores,
    evaluate_scoring_columns,
    fit_pairwise_ranker,
    run_groupkfold_ablation,
    standardize_within_sample,
)
from segqual.image_morph import compute_image_morph_features


class TestDataHelpers(unittest.TestCase):
    def test_select_informative_z_indices(self) -> None:
        mask = np.zeros((20, 8, 8), dtype=bool)
        mask[5:15, 2:4, 2:4] = True
        idx = select_informative_z_indices(mask, n_slices=4)
        self.assertGreaterEqual(len(idx), 1)
        self.assertTrue(np.all((idx >= 5) & (idx < 15)))

        empty = np.zeros((20, 8, 8), dtype=bool)
        idx_empty = select_informative_z_indices(empty, n_slices=5)
        self.assertEqual(len(idx_empty), 5)
        self.assertEqual(int(idx_empty[0]), 0)
        self.assertEqual(int(idx_empty[-1]), 19)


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


class TestDinoScoring(unittest.TestCase):
    def test_pool_and_score_2d_and_3d(self) -> None:
        gh, gw, feat_dim = 16, 16, 12
        h, w = 64, 64
        gt = np.zeros((h, w), dtype=np.uint8)
        gt[16:48, 16:48] = 1
        gt[24:40, 24:40] = 2

        hard, soft, purity = pool_mask_to_patch_grid(gt, gh, gw, num_classes=3)
        self.assertEqual(hard.shape, (gh, gw))
        self.assertEqual(soft.shape, (gh, gw, 3))
        self.assertTrue(np.allclose(np.sum(soft, axis=-1), 1.0))
        self.assertTrue(np.all((purity >= 0.0) & (purity <= 1.0)))

        # Build clean orthogonal class embeddings on the patch grid.
        rng = np.random.default_rng(7)
        class_vecs = np.eye(3, feat_dim, dtype=np.float32)
        feats = class_vecs[hard] + 0.05 * rng.standard_normal((gh, gw, feat_dim)).astype(np.float32)
        feats /= np.linalg.norm(feats, axis=-1, keepdims=True)

        shifted = np.roll(gt, shift=16, axis=1)
        empty = np.zeros_like(gt)

        res = score_candidates_from_patch_features(
            patch_feats=feats,
            preds_slices={"aligned": gt, "shifted": shifted, "empty": empty},
            is_multiclass=True,
            num_classes=3,
            rca_lambda=1.0,
        )
        a = res.candidate_scores["aligned"]
        s = res.candidate_scores["shifted"]
        e = res.candidate_scores["empty"]
        self.assertGreater(a["dino_compactness"], s["dino_compactness"])
        self.assertGreater(a["dino_proto_margin"], s["dino_proto_margin"])
        self.assertGreater(a["dino_boundary_jump"], s["dino_boundary_jump"])
        self.assertGreater(a["dino_rca_dice"], s["dino_rca_dice"])
        self.assertEqual(e["dino_rca_dice"], 0.0)
        self.assertEqual(res.mean_rca_residual.shape, (1, gh, gw))
        self.assertTrue(np.all((res.mean_rca_residual >= 0.0) & (res.mean_rca_residual <= 1.0)))

        # 3D multi-slice test
        gt_3d = np.stack([gt, gt, gt], axis=0)
        shifted_3d = np.stack([shifted, shifted, shifted], axis=0)
        feats_3d = np.stack([feats, feats, feats], axis=0)
        res_3d = score_candidates_from_patch_features(
            patch_feats=feats_3d,
            preds_slices={"aligned": gt_3d, "shifted": shifted_3d},
            is_multiclass=True,
            num_classes=3,
            rca_lambda=1.0,
        )
        self.assertGreater(
            res_3d.candidate_scores["aligned"]["dino_rca_dice"],
            res_3d.candidate_scores["shifted"]["dino_rca_dice"],
        )

    def test_all_empty_edge_case(self) -> None:
        feats = np.ones((1, 8, 8, 6), dtype=np.float32)
        empty = np.zeros((32, 32), dtype=np.uint8)
        res = score_candidates_from_patch_features(
            patch_feats=feats,
            preds_slices={"a": empty, "b": empty},
            is_multiclass=False,
            num_classes=2,
        )
        for cand in ("a", "b"):
            for v in res.candidate_scores[cand].values():
                self.assertEqual(v, 0.0)
        self.assertTrue(np.all(res.mean_rca_residual == 0.0))


class TestFusionAndCV(unittest.TestCase):
    def test_standardization_fusion_and_groupkfold(self) -> None:
        rng = np.random.default_rng(101)
        rows = []
        for b_idx in range(1, 5):
            batch_id = f"batch_{b_idx:02d}"
            for s_idx in range(4):
                sample_id = f"{batch_id}_img_{s_idx}"
                gt_dices = [1.0, 0.92, 0.85, 0.78]
                for c_idx, cand in enumerate(("A", "B", "C", "D")):
                    y = gt_dices[c_idx]
                    rows.append(
                        {
                            "dataset": "cryofib",
                            "sample_id": sample_id,
                            "batch_id": batch_id,
                            "candidate": cand,
                            "gt_slot": "A",
                            "gt_dice": y,
                            "mean_pairwise_dice": 0.9 if c_idx > 0 else 0.8,
                            "neg_speckle_count_log": y + 0.05 * rng.standard_normal(),
                            "boundary_grad_contrast": y + 0.05 * rng.standard_normal(),
                            "dino_rca_dice": y + 0.05 * rng.standard_normal(),
                        }
                    )

        df = pd.DataFrame(rows)
        feat_cols = [
            "mean_pairwise_dice",
            "neg_speckle_count_log",
            "boundary_grad_contrast",
            "dino_rca_dice",
        ]
        df_std = standardize_within_sample(df, feat_cols, mode="zscore")
        # Check within-sample mean ~ 0
        sample0 = df_std[df_std["sample_id"] == "batch_01_img_0"]
        self.assertAlmostEqual(float(sample0["dino_rca_dice"].mean()), 0.0, places=6)

        df_std = add_family_and_zeroshot_scores(df_std)
        self.assertIn("zs_balanced_all", df_std.columns)

        w = fit_pairwise_ranker(
            df_std,
            feature_cols=["fam_consensus", "fam_morph", "fam_image", "fam_dino"],
            non_negative=True,
        )
        self.assertTrue(np.all(w >= -1e-12))
        self.assertGreater(float(np.sum(w)), 0.0)

        oof, fold_info = run_groupkfold_ablation(
            df_std,
            feature_cols=["fam_consensus", "fam_morph", "fam_image", "fam_dino"],
            group_col="batch_id",
            non_negative=True,
        )
        self.assertEqual(len(fold_info), 4)
        self.assertFalse(oof.isna().any())
        df_std["cv_score"] = oof

        ev = evaluate_scoring_columns(df_std, ["zs_balanced_all", "cv_score"])
        self.assertGreater(ev["cv_score"]["top1_acc"], 0.85)
        self.assertGreater(ev["zs_balanced_all"]["mean_spearman_rho"], 0.80)


if __name__ == "__main__":
    unittest.main()
