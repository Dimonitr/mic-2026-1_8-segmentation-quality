"""Per-candidate scoring pipeline: reference + critic networks and single-mask image/shape features.

Every quantity here is computed from (image, one candidate mask) only. In particular the 3D
image/shape features are evaluated on Z-slices spaced evenly through the volume (chosen without
looking at any mask) and with each candidate's *own* foreground as region of interest, so a
candidate's features never depend on which other candidates exist.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .data_loader import SampleRecord, load_mid_slice, load_sampled_slices
from .image_morph import compute_image_morph_features
from .metrics import dice_binary, multiclass_dice
from .reference_seg import (
    load_checkpoint,
    make_folds,
    predict_prob,
    score_binary_candidate,
    score_multiclass_candidate,
)


class FoldModels:
    """All fold checkpoints of one model family (reference or critic) for one dataset."""

    def __init__(self, models_dir: Path | str, dataset: str, device):
        paths = sorted((Path(models_dir) / dataset).glob("fold*.pt"), key=lambda p: int(p.stem[4:]))
        if not paths:
            raise FileNotFoundError(f"No checkpoints in {Path(models_dir) / dataset}")
        self.models, self.fold_keys, self.cfg = [], [], None
        for p in paths:
            m, cfg, ck = load_checkpoint(p, device)
            self.models.append(m)
            self.fold_keys.append(str(ck["held_out_key"]))
            self.cfg = cfg
        self.oof: Dict[str, int] = {}

    def enable_out_of_fold(self, records: Sequence[SampleRecord], dataset: str) -> None:
        """Map each GT training sample to the one fold model that never saw it."""
        folds = make_folds(records, dataset)
        expected = [f["held_out_key"] for f in folds]
        if expected != self.fold_keys:
            raise RuntimeError(f"Fold definition mismatch: checkpoints {self.fold_keys} vs data {expected}")
        self.oof = {str(r.image_path.resolve()): i for i, f in enumerate(folds) for r in f["val"]}

    def for_record(self, rec: SampleRecord) -> Tuple[list, str]:
        i = self.oof.get(str(rec.image_path.resolve()))
        return ([self.models[i]], "oof") if i is not None else (self.models, f"ensemble{len(self.models)}")


def evenly_spaced_z(z_dim: int, n_slices: int) -> np.ndarray:
    return np.unique(np.linspace(0, z_dim - 1, min(n_slices, z_dim)).round().astype(int))


def single_mask_features(rec: SampleRecord, preds: Dict[str, np.ndarray], device: str = "cpu",
                         n_3d_slices: int = 32) -> Dict[str, Dict[str, float]]:
    """Classical image-alignment + morphology features, one candidate at a time."""
    shape = next(iter(preds.values())).shape
    if len(shape) == 3:
        z = evenly_spaced_z(shape[0], n_3d_slices)
        raw = load_sampled_slices(rec.image_path, z)
    else:
        z, raw = None, load_mid_slice(rec.image_path)
    out = {}
    for name, mask in preds.items():
        out[name] = compute_image_morph_features(
            raw_slices=raw, preds_dict={name: mask}, is_multiclass=rec.is_multiclass,
            num_classes=rec.num_classes, z_indices=z, fg_union_mask=None, device=device,
        )[name]
    return out


def score_sample(rec: SampleRecord, image: np.ndarray, preds: Dict[str, np.ndarray], gt: Optional[np.ndarray],
                 ref: FoldModels, crit: FoldModels, device, tta_ref: bool = True, tta_crit: bool = False,
                 feature_device: str = "cpu", n_3d_slices: int = 32,
                 save_ref_prob: Optional[Path] = None, save_crit_maps: Optional[Path] = None) -> List[dict]:
    """All per-candidate scores for one sample (rows ready for a DataFrame)."""
    import torch

    ref_models, ref_mode = ref.for_record(rec)
    crit_models, crit_mode = crit.for_record(rec)
    prob = predict_prob(ref_models, image, ref.cfg, device, tta=tta_ref)
    prob_t = torch.from_numpy(prob).to(device)
    if save_ref_prob is not None:
        save_ref_prob.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_ref_prob, prob_u8=np.round(prob * 255).astype(np.uint8))
    feats = single_mask_features(rec, preds, device=feature_device, n_3d_slices=n_3d_slices)
    score = score_multiclass_candidate if rec.is_multiclass else score_binary_candidate

    rows, crit_maps = [], {}
    for cand, mask in preds.items():
        mask_t = torch.from_numpy(mask).to(device)
        cprob = predict_prob(crit_models, image, crit.cfg, device, tta=tta_crit, cond_mask=mask)
        if save_crit_maps is not None:
            crit_maps[cand] = np.round(cprob * 255).astype(np.uint8)
        sc_ref = score(mask_t, prob_t)
        sc_crit = {k.replace("ref_", "crit_", 1): v for k, v in score(mask_t, torch.from_numpy(cprob).to(device)).items()}
        if gt is None:
            gd = np.nan
        elif rec.is_multiclass:
            gd = multiclass_dice(mask, gt, num_classes=rec.num_classes)[0]
        else:
            gd = dice_binary(mask, gt)
        rows.append({
            "dataset": rec.dataset, "sample_id": rec.sample_id, "batch_id": rec.batch_id, "candidate": cand,
            "gt_slot": rec.gt_slot or "", "source": (rec.slot_sources or {}).get(cand, ""),
            "ref_mode": ref_mode, "crit_mode": crit_mode, "gt_dice": gd,
            **sc_ref, **sc_crit, **feats[cand],
        })
    if save_crit_maps is not None:
        save_crit_maps.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_crit_maps, **crit_maps)
    return rows
