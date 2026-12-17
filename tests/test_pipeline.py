"""Unit tests for the reference/critic scoring pipeline, folds, final ranker and exporter."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from segqual.data_loader import SampleRecord  # noqa: E402
from segqual.export import export_rankings, rank_within_roi  # noqa: E402
from segqual.reference_seg import (  # noqa: E402
    CONFIGS,
    _tta_flip_sets,
    make_folds,
    normalize_image,
    score_binary_candidate,
    score_multiclass_candidate,
)


def _rec(sid, batch=None, gt=True, ds="cryoet"):
    return SampleRecord(ds, sid, batch, ds == "cryofib", 5 if ds == "cryofib" else 2,
                        Path(f"/x/{sid}.tif"), {"pred_1": Path(f"/x/{sid}_pred_1.tif")},
                        gt_path=Path(f"/x/{sid}_gt.tif") if gt else None)


class TestBinaryScoring(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.gt = np.zeros((8, 32, 32), bool)
        self.gt[2:6, 8:24, 8:24] = True
        # Confident, slightly noisy reference probability.
        self.prob = np.clip(self.gt * 0.9 + 0.05 + rng.normal(0, 0.02, self.gt.shape), 0, 1).astype(np.float32)

    def test_perfect_mask_scores_highest(self):
        eroded = self.gt.copy()
        eroded[2:6, 8:10] = False
        dilated = self.gt.copy()
        dilated[2:6, 6:26, 6:26] = True
        s_gt, s_er, s_di = (score_binary_candidate(m, self.prob) for m in (self.gt, eroded, dilated))
        for key in ("ref_soft_dice", "ref_hard_dice", "ref_conf_dice", "ref_neg_err_frac"):
            self.assertGreater(s_gt[key], s_er[key], key)
            self.assertGreater(s_gt[key], s_di[key], key)
        self.assertAlmostEqual(s_gt["ref_hard_dice"], 1.0, places=5)
        # Subset -> FN mass only; superset -> FP mass dominates.
        self.assertGreater(s_er["ref_fn_frac"], s_er["ref_fp_frac"])
        self.assertGreater(s_di["ref_fp_frac"], s_di["ref_fn_frac"])

    def test_independent_of_other_candidates(self):
        # Score is a pure function of (mask, prob): calling order / batch contents cannot matter.
        a = score_binary_candidate(self.gt, self.prob)
        _ = score_binary_candidate(~self.gt, self.prob)
        self.assertEqual(a, score_binary_candidate(self.gt, self.prob))


class TestMulticlassScoring(unittest.TestCase):
    def test_matches_multiclass_dice_for_onehot_prob(self):
        from segqual.metrics import multiclass_dice

        rng = np.random.default_rng(1)
        ref = rng.integers(0, 5, (16, 24))
        cand = ref.copy()
        cand[:4] = 3
        prob = np.eye(5, dtype=np.float32)[ref].transpose(2, 0, 1)
        s = score_multiclass_candidate(cand, prob)
        expected = multiclass_dice(cand, ref, num_classes=5)[0]
        self.assertAlmostEqual(s["ref_hard_dice"], expected, places=5)
        self.assertAlmostEqual(s["ref_soft_dice"], expected, places=5)
        self.assertGreater(score_multiclass_candidate(ref, prob)["ref_soft_dice"], s["ref_soft_dice"])


class TestFoldsAndNormalization(unittest.TestCase):
    def test_leave_one_volume_out(self):
        recs = [_rec(f"V{i}") for i in range(5)] + [_rec("U", gt=False)]
        folds = make_folds(recs, "cryoet")
        self.assertEqual([f["held_out_key"] for f in folds], [f"V{i}" for i in range(5)])
        for f in folds:
            self.assertEqual(len(f["val"]), 1)
            self.assertNotIn(f["val"][0], f["train"])
            self.assertTrue(all(r.gt_path is not None for r in f["train"]))

    def test_cryofib_folds_follow_lamella_groups(self):
        from segqual.splits import CRYOFIB_GROUPS_CSV

        groups = pd.read_csv(CRYOFIB_GROUPS_CSV, dtype=str)
        self.assertEqual(len(groups), 169)
        # a physical lamella never spans two folds (otherwise near-copies leak into training)
        self.assertTrue((groups.groupby("lamella_group")["cv_fold"].nunique() == 1).all())
        fold_of = dict(zip(groups["sample_id"], groups["cv_fold"]))
        recs = [_rec(s, batch=b, ds="cryofib") for s, b in zip(groups["sample_id"], groups["batch_id"])]
        folds = make_folds(recs, "cryofib")
        self.assertEqual(len(folds), groups["cv_fold"].nunique())
        for f in folds:
            self.assertTrue(all(fold_of[r.sample_id] == f["held_out_key"] for r in f["val"]))
            self.assertTrue(all(fold_of[r.sample_id] != f["held_out_key"] for r in f["train"]))

    def test_cryofib_unknown_gt_sample_raises(self):
        with self.assertRaises(KeyError):
            make_folds([_rec("img_9999", batch="batch_01", ds="cryofib")], "cryofib")

    def test_normalize_range(self):
        img = np.random.default_rng(0).normal(100, 20, (4, 64, 64)).astype(np.float32)
        out = normalize_image(img)
        self.assertEqual(out.dtype, np.float32)
        self.assertGreaterEqual(out.min(), 0.0)
        self.assertLessEqual(out.max(), 1.0)

    def test_tta_sets(self):
        self.assertEqual(len(_tta_flip_sets(CONFIGS["cryoet"], True)), 4)
        self.assertEqual(len(_tta_flip_sets(CONFIGS["cryofib"], True)), 2)
        self.assertEqual(_tta_flip_sets(CONFIGS["sct"], False), [()])


class TestExporter(unittest.TestCase):
    def test_file_only_csvs_and_ordering(self):
        df = pd.DataFrame({
            "sample_id": ["R2", "R2", "R1", "R1", "R1"],
            "file": ["R2_b.tif", "R2_a.tif", "R1_x.tif", "R1_y.tif", "R1_z.tif"],
            "score": [0.1, 0.9, 0.5, 0.5, 0.7],
        })
        ordered = rank_within_roi(df, "score")
        self.assertEqual(ordered["file"].tolist(), ["R1_z.tif", "R1_x.tif", "R1_y.tif", "R2_a.tif", "R2_b.tif"])
        with tempfile.TemporaryDirectory() as td:
            w = export_rankings(df, "score", "toy", td)
            with open(w["combined"], newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ["file"])
            self.assertTrue(all(len(r) == 1 for r in rows))
            self.assertEqual([r[0] for r in rows[1:]], ordered["file"].tolist())
            with open(Path(td) / "toy" / "R2.csv", newline="") as f:
                self.assertEqual(list(csv.reader(f)), [["file"], ["R2_a.tif"], ["R2_b.tif"]])

    def test_nan_scores_rejected(self):
        df = pd.DataFrame({"sample_id": ["R"], "file": ["f"], "score": [np.nan]})
        with self.assertRaises(ValueError):
            rank_within_roi(df, "score")


class TestTransformsAndModels(unittest.TestCase):
    """Lightweight CPU checks that MONAI/smp pieces wire up (tiny inputs)."""

    def test_train_transforms_shapes(self):
        from segqual.reference_seg import build_train_transforms

        rng = np.random.default_rng(0)
        cfg = replace(CONFIGS["cryoet"], patch_size=(16, 32, 32), crops_per_item=2)
        lbl = np.zeros((1, 24, 48, 48), np.uint8)
        lbl[0, 8:16, 10:30, 10:30] = 1
        out = build_train_transforms(cfg)({"image": rng.random((1, 24, 48, 48), dtype=np.float32), "label": lbl})
        self.assertEqual(len(out), 2)
        self.assertEqual(tuple(out[0]["image"].shape), (1, 16, 32, 32))
        self.assertNotIn("label_fg_indices", out[0])

        cfg2 = replace(CONFIGS["cryofib"], patch_size=(32, 32), crops_per_item=3)
        lbl2 = rng.integers(0, 5, (1, 64, 96)).astype(np.uint8)
        out2 = build_train_transforms(cfg2)({"image": rng.random((1, 64, 96), dtype=np.float32), "label": lbl2})
        self.assertEqual(len(out2), 3)
        self.assertEqual(tuple(out2[0]["label"].shape), (1, 32, 32))

    def test_gpu_intensity_aug_on_batch(self):
        import torch

        from segqual.reference_seg import apply_per_sample, build_gpu_intensity_transforms

        x = torch.rand(3, 1, 8, 16, 16)
        y = apply_per_sample(build_gpu_intensity_transforms(), x)
        self.assertEqual(tuple(y.shape), tuple(x.shape))
        self.assertEqual(y.dtype, torch.float32)
        self.assertTrue(torch.isfinite(y).all())

    def test_predict_prob_shapes(self):
        import torch

        from segqual.reference_seg import build_model, predict_prob

        torch.manual_seed(0)
        cfg = replace(CONFIGS["cryoet"], patch_size=(16, 32, 32), sw_batch_size=2)
        m = build_model(cfg).eval()
        p = predict_prob([m], np.random.default_rng(0).random((20, 40, 36), dtype=np.float32), cfg, torch.device("cpu"))
        self.assertEqual(p.shape, (20, 40, 36))
        self.assertTrue(np.all((p >= 0) & (p <= 1)))

        cfg2 = CONFIGS["cryofib"]
        m2 = build_model(cfg2, pretrained=False).eval()
        p2 = predict_prob([m2], np.random.default_rng(0).random((50, 70), dtype=np.float32), cfg2, torch.device("cpu"))
        self.assertEqual(p2.shape, (5, 50, 70))
        np.testing.assert_allclose(p2.sum(0), 1.0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()


class TestCritic(unittest.TestCase):
    def test_critic_channels_and_transforms(self):
        import torch

        from segqual.reference_seg import as_critic, build_train_transforms, critic_input

        c3, c2 = as_critic(CONFIGS["cryoet"]), as_critic(CONFIGS["cryofib"])
        self.assertEqual((CONFIGS["cryoet"].in_channels, c3.in_channels, c2.in_channels), (1, 2, 6))
        x = critic_input(torch.rand(2, 1, 8, 8), torch.randint(0, 5, (2, 1, 8, 8)), c2)
        self.assertEqual(tuple(x.shape), (2, 6, 8, 8))
        torch.testing.assert_close(x[:, 1:].sum(1), torch.ones(2, 8, 8))

        rng = np.random.default_rng(0)
        cfg = replace(c3, patch_size=(16, 32, 32), crops_per_item=2)
        lbl = np.zeros((1, 24, 48, 48), np.uint8)
        lbl[0, 8:16, 10:30, 10:30] = 1
        cands = np.stack([lbl[0], np.roll(lbl[0], 2, axis=1), lbl[0]])
        out = build_train_transforms(cfg)({"image": rng.random((1, 24, 48, 48), dtype=np.float32), "label": lbl, "cands": cands})
        self.assertEqual(tuple(out[0]["cands"].shape), (3, 16, 32, 32))
        # Crops of label and of the GT copy inside cands must stay spatially aligned.
        torch.testing.assert_close(torch.as_tensor(out[0]["cands"][0]).float(), torch.as_tensor(out[0]["label"][0]).float())

    def test_critic_predict_and_checkpoint_roundtrip(self):
        import torch

        from segqual.reference_seg import as_critic, build_model, load_checkpoint, predict_prob, save_checkpoint

        cfg = replace(as_critic(CONFIGS["cryoet"]), patch_size=(16, 32, 32), sw_batch_size=2)
        m = build_model(cfg).eval()
        img = np.random.default_rng(0).random((20, 40, 36), dtype=np.float32)
        mask = (img > 0.5).astype(np.uint8)
        p = predict_prob([m], img, cfg, torch.device("cpu"), tta=False, cond_mask=mask)
        self.assertEqual(p.shape, img.shape)
        with self.assertRaises(ValueError):
            predict_prob([m], img, cfg, torch.device("cpu"), tta=False)
        with tempfile.TemporaryDirectory() as td:
            save_checkpoint(Path(td) / "f.pt", m, cfg, 0, "V0")
            m2, cfg2, _ = load_checkpoint(Path(td) / "f.pt", torch.device("cpu"))
            self.assertTrue(cfg2.critic)
            np.testing.assert_allclose(predict_prob([m2], img, cfg2, torch.device("cpu"), tta=False, cond_mask=mask), p, atol=1e-5)


class TestFinalRanker(unittest.TestCase):
    def _toy(self, n_samples=12, k=4, seed=0):
        rng = np.random.default_rng(seed)
        rows = []
        for s in range(n_samples):
            for c in range(k):
                q = rng.random()
                rows.append({"dataset": "toy", "sample_id": f"S{s}", "batch_id": f"b{s % 3}", "candidate": f"c{c}",
                             "gt_dice": q, "good": q + rng.normal(0, 0.05) + 5 * (s % 2),  # per-sample offset
                             "noise": rng.normal(), "source": "proofread" if c == 0 else "model"})
        return pd.DataFrame(rows)

    def test_global_pairwise_learns_signal_and_is_single_mask(self):
        from segqual.final_ranker import FinalSpec, fit, out_of_fold, predict

        df = self._toy()
        spec = FinalSpec(kind="pairwise", features=["good", "noise"], standardize="global", group_col="batch_id")
        model = fit(df, spec)
        self.assertGreater(model["weights"]["good"], abs(model["weights"]["noise"]))
        # Global standardization: a candidate's score does not change when other candidates are dropped.
        full = predict(df, model)
        sub = predict(df.iloc[::2], model)
        np.testing.assert_allclose(full.iloc[::2].to_numpy(), sub.to_numpy())
        oof = out_of_fold(df, spec)
        self.assertFalse(oof.isna().any())

    def test_column_and_within_spec(self):
        from segqual.final_ranker import FinalSpec, fit, out_of_fold, predict

        df = self._toy()
        col = FinalSpec(kind="column", column="good")
        np.testing.assert_allclose(predict(df, fit(df, col)), df["good"])
        within = FinalSpec(kind="pairwise", features=["good", "noise"], standardize="within",
                           target="is_proofread", group_col="batch_id")
        oof = out_of_fold(df, within)
        self.assertEqual(int(oof.notna().sum()), len(df))


class TestPipelineFeatures(unittest.TestCase):
    def _record(self, td, shape):
        import tifffile

        rng = np.random.default_rng(0)
        img = rng.random(shape, dtype=np.float32)
        path = Path(td) / "img.tif"
        tifffile.imwrite(path, img)
        return SampleRecord("toy", "S0", None, False, 2, path, {}), img

    def test_3d_features_independent_of_other_candidates(self):
        from segqual.pipeline import evenly_spaced_z, single_mask_features

        np.testing.assert_array_equal(evenly_spaced_z(10, 4), [0, 3, 6, 9])
        with tempfile.TemporaryDirectory() as td:
            rec, img = self._record(td, (12, 40, 40))
            a = np.zeros(img.shape, np.uint8)
            a[3:9, 10:30, 10:30] = 1
            b = np.zeros(img.shape, np.uint8)
            b[0:12, 0:20, 0:40] = 1  # very different second candidate
            alone = single_mask_features(rec, {"a": a}, n_3d_slices=6)["a"]
            both = single_mask_features(rec, {"a": a, "b": b}, n_3d_slices=6)["a"]
            self.assertEqual(alone, both)
            self.assertIn("region_texture_r2", alone)
            self.assertIn("morph_stability", alone)
