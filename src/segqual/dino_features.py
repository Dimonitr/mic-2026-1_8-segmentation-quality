"""Phase 2 frozen DINOv2 dense feature alignment and spatial-block Reverse Classification Accuracy.

Layer A (pure NumPy/SciPy) scores candidate masks given precomputed patch features without
requiring PyTorch. Layer B (`DinoV2Extractor`) wraps optional GPU extraction via timm,
torch.hub, or transformers using FP16 autocast (safe for Tesla V100).

Strictly unsupervised: never accesses ground truth or candidate source metadata.
"""

from __future__ import annotations

import zipfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib import format as np_format
from scipy import linalg as scipy_linalg
from scipy import ndimage as ndi

from .metrics import dice_binary, multiclass_dice

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_TIMM_MODEL_MAP = {
    "dinov2_vits14_reg": "vit_small_patch14_reg4_dinov2.lvd142m",
    "dinov2_vitb14_reg": "vit_base_patch14_reg4_dinov2.lvd142m",
    "dinov2_vitl14_reg": "vit_large_patch14_reg4_dinov2.lvd142m",
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
}

_HF_MODEL_MAP = {
    "dinov2_vits14_reg": "facebook/dinov2-with-registers-small",
    "dinov2_vitb14_reg": "facebook/dinov2-with-registers-base",
    "dinov2_vitl14_reg": "facebook/dinov2-with-registers-large",
    "dinov2_vits14": "facebook/dinov2-small",
    "dinov2_vitb14": "facebook/dinov2-base",
    "dinov2_vitl14": "facebook/dinov2-large",
}


@dataclass
class DinoScoreResult:
    """Unsupervised DINOv2 alignment scores and spatial RCA error-residual maps."""

    candidate_scores: Dict[str, Dict[str, float]]
    rca_residual_by_cand: Dict[str, np.ndarray]
    mean_rca_residual: np.ndarray


def pool_mask_to_patch_grid(
    mask_2d: np.ndarray,
    grid_h: int,
    grid_w: int,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool a pixel-resolution 2D label mask onto a (grid_h, grid_w) patch grid.

    Returns:
        hard_labels: uint8 array of shape (grid_h, grid_w).
        soft_probs: float32 array of shape (grid_h, grid_w, num_classes).
        purity: float32 array of shape (grid_h, grid_w) with max class fraction per patch.
    """
    if mask_2d.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask_2d.shape}.")
    h, w = mask_2d.shape
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({grid_h}, {grid_w}).")

    row_bin = (np.arange(h, dtype=np.int64) * grid_h) // h
    col_bin = (np.arange(w, dtype=np.int64) * grid_w) // w
    patch_idx = row_bin[:, None] * grid_w + col_bin[None, :]
    cls_idx = np.clip(mask_2d.astype(np.int64, copy=False), 0, num_classes - 1)

    flat_code = patch_idx.ravel() * num_classes + cls_idx.ravel()
    counts = (
        np.bincount(flat_code, minlength=grid_h * grid_w * num_classes)
        .reshape(grid_h, grid_w, num_classes)
        .astype(np.float32)
    )
    totals = np.maximum(np.sum(counts, axis=-1, keepdims=True), 1.0)
    soft_probs = (counts / totals).astype(np.float32, copy=False)
    hard_labels = np.argmax(soft_probs, axis=-1).astype(np.uint8)
    purity = np.max(soft_probs, axis=-1).astype(np.float32)
    return hard_labels, soft_probs, purity


def _l2_normalize_last(arr: np.ndarray) -> np.ndarray:
    """L2-normalize an array along its last dimension."""
    arr_f = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr_f, axis=-1, keepdims=True)
    return (arr_f / np.maximum(norms, np.float32(1e-8))).astype(np.float32, copy=False)


def _normalize_mask_slices(mask: np.ndarray, expected_slices: int) -> np.ndarray:
    """Coerce a (H, W) or (S, H, W) mask into (S, H, W)."""
    arr = np.asarray(mask)
    if arr.ndim == 2:
        if expected_slices != 1:
            raise ValueError(
                f"Got 2D mask of shape {arr.shape} but patch_feats has {expected_slices} slices."
            )
        return arr[None, ...]
    if arr.ndim == 3:
        if arr.shape[0] != expected_slices:
            raise ValueError(
                f"Mask slice count {arr.shape[0]} != patch_feats slice count {expected_slices}."
            )
        return arr
    raise ValueError(f"Expected 2D or 3D mask slices, got shape {arr.shape}.")


def _resolve_cuda_device(device: str) -> Any:
    if not device or not device.strip().lower().startswith("cuda"):
        return None
    try:
        import torch

        if torch.cuda.is_available():
            return torch.device(device)
    except Exception:
        return None
    return None


def score_candidates_from_patch_features(
    patch_feats: np.ndarray,
    preds_slices: Dict[str, np.ndarray],
    is_multiclass: bool,
    num_classes: int = 2,
    rca_lambda: float = 10.0,
    n_blocks: int = 4,
    device: str = "cpu",
) -> DinoScoreResult:
    """Score candidate masks against frozen DINOv2 patch features via compactness & spatial RCA.

    Args:
        patch_feats: Array of shape (S, Gh, Gw, D) or (Gh, Gw, D), L2-normalized per patch.
        preds_slices: Mapping candidate -> mask of shape (S, H, W) or (H, W).
        is_multiclass: Whether masks carry multiclass labels.
        num_classes: Number of classes (2 for binary, 5 for Cryo-FIB).
        rca_lambda: L2 ridge regularization penalty for the spatial-block linear RCA probe.
        n_blocks: Spatial checkerboard subdivisions per axis (4 -> 4x4 blocks grouped into 4 folds).
        device: 'cpu' or 'cuda' (runs Cholesky solves & prototype dot products on GPU).

    Returns:
        DinoScoreResult with per-candidate scores and (S, Gh, Gw) RCA error residual maps.
    """
    feats = np.asarray(patch_feats, dtype=np.float32)
    if feats.ndim == 3:
        feats = feats[None, ...]
    if feats.ndim != 4:
        raise ValueError(f"Expected patch_feats of shape (S, Gh, Gw, D), got {feats.shape}.")
    feats = _l2_normalize_last(feats)
    num_slices, grid_h, grid_w, feat_dim = feats.shape
    num_patches = num_slices * grid_h * grid_w

    names = list(preds_slices.keys())
    if not names:
        return DinoScoreResult(
            candidate_scores={},
            rca_residual_by_cand={},
            mean_rca_residual=np.zeros((num_slices, grid_h, grid_w), dtype=np.float32),
        )

    torch_device = _resolve_cuda_device(device)
    use_gpu = torch_device is not None

    rows = (np.arange(grid_h, dtype=np.int64) * n_blocks) // max(grid_h, 1)
    cols = (np.arange(grid_w, dtype=np.int64) * n_blocks) // max(grid_w, 1)
    fold_2d = ((rows[:, None] % 2) * 2 + (cols[None, :] % 2)).astype(np.int64)
    folds_flat = np.broadcast_to(fold_2d[None, :, :], (num_slices, grid_h, grid_w)).ravel()

    reg_vec = np.full(feat_dim + 1, float(rca_lambda), dtype=np.float64)
    reg_vec[-1] = 1e-4

    if use_gpu:
        import torch

        feats_gpu = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)).to(torch_device)
        edge_h_dist = (
            (1.0 - torch.sum(feats_gpu[:, :, :-1, :] * feats_gpu[:, :, 1:, :], dim=-1))
            .cpu()
            .numpy()
            if grid_w > 1
            else np.empty((num_slices, grid_h, 0), dtype=np.float32)
        )
        edge_v_dist = (
            (1.0 - torch.sum(feats_gpu[:, :-1, :, :] * feats_gpu[:, 1:, :, :], dim=-1))
            .cpu()
            .numpy()
            if grid_h > 1
            else np.empty((num_slices, 0, grid_w), dtype=np.float32)
        )
        feats_flat_gpu = feats_gpu.reshape(num_patches, feat_dim).to(torch.float64)
        del feats_gpu
        x_aug_gpu = torch.cat(
            [feats_flat_gpu, torch.ones((num_patches, 1), dtype=torch.float64, device=torch_device)],
            dim=1,
        )
        reg_diag_gpu = torch.diag(torch.from_numpy(reg_vec).to(torch_device))
        folds_gpu = torch.from_numpy(folds_flat).to(torch_device)
        fold_cache_gpu: List[Tuple[Any, Any, Any, Any, Any]] = []
        for fold_id in range(4):
            te_mask = folds_gpu == fold_id
            tr_mask = ~te_mask
            if not bool(te_mask.any()) or not bool(tr_mask.any()):
                continue
            x_tr = x_aug_gpu[tr_mask]
            x_te = x_aug_gpu[te_mask]
            gram = x_tr.T @ x_tr + reg_diag_gpu
            chol_l = torch.linalg.cholesky(gram)
            fold_cache_gpu.append((tr_mask, te_mask, x_tr, x_te, chol_l))
        del x_aug_gpu, reg_diag_gpu, folds_gpu
    else:
        edge_h_dist = (
            1.0 - np.sum(feats[:, :, :-1, :] * feats[:, :, 1:, :], axis=-1)
            if grid_w > 1
            else np.empty((num_slices, grid_h, 0), dtype=np.float32)
        )
        edge_v_dist = (
            1.0 - np.sum(feats[:, :-1, :, :] * feats[:, 1:, :, :], axis=-1)
            if grid_h > 1
            else np.empty((num_slices, 0, grid_w), dtype=np.float32)
        )
        feats_flat = feats.reshape(num_patches, feat_dim).astype(np.float64, copy=False)
        x_aug = np.concatenate([feats_flat, np.ones((num_patches, 1), dtype=np.float64)], axis=1)
        fold_cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]] = []
        for fold_id in range(4):
            te_mask = folds_flat == fold_id
            tr_mask = ~te_mask
            if not np.any(te_mask) or not np.any(tr_mask):
                continue
            x_tr = x_aug[tr_mask]
            x_te = x_aug[te_mask]
            gram = x_tr.T @ x_tr
            gram[np.diag_indices_from(gram)] += reg_vec
            cho = scipy_linalg.cho_factor(gram, lower=True, check_finite=False)
            fold_cache.append((tr_mask, te_mask, x_tr, x_te, cho))

    candidate_scores: Dict[str, Dict[str, float]] = {}
    rca_residual_by_cand: Dict[str, np.ndarray] = {}
    residual_acc = np.zeros((num_slices, grid_h, grid_w), dtype=np.float64)
    patch_row_idx = np.arange(num_patches)

    for name in names:
        mask_slices = _normalize_mask_slices(preds_slices[name], expected_slices=num_slices)
        hard_list = []
        soft_list = []
        purity_list = []
        for s_i in range(num_slices):
            h_s, s_s, p_s = pool_mask_to_patch_grid(
                mask_slices[s_i], grid_h=grid_h, grid_w=grid_w, num_classes=num_classes
            )
            hard_list.append(h_s)
            soft_list.append(s_s)
            purity_list.append(p_s)

        hard_grid = np.stack(hard_list, axis=0)
        soft_grid = np.stack(soft_list, axis=0)
        purity_grid = np.stack(purity_list, axis=0)

        hard_flat = hard_grid.ravel()
        soft_flat = soft_grid.reshape(num_patches, num_classes).astype(np.float64, copy=False)
        purity_flat = purity_grid.ravel()

        present_classes = [int(c) for c in np.unique(hard_flat)]
        if len(present_classes) < 2 or not np.any(hard_flat > 0):
            candidate_scores[name] = {
                "dino_compactness": 0.0,
                "dino_proto_margin": 0.0,
                "dino_boundary_jump": 0.0,
                "dino_rca_dice": 0.0,
            }
            zero_res = np.zeros((num_slices, grid_h, grid_w), dtype=np.float32)
            rca_residual_by_cand[name] = zero_res
            continue

        # 1. Prototype compactness & prototype margin.
        if use_gpu:
            import torch

            hard_flat_gpu = torch.from_numpy(hard_flat.astype(np.int64, copy=False)).to(torch_device)
            purity_gpu = torch.from_numpy(purity_flat).to(torch_device)
            proto_list = []
            for cls_id in sorted(present_classes):
                cls_mask_g = hard_flat_gpu == cls_id
                pure_mask_g = cls_mask_g & (purity_gpu >= 0.65)
                use_mask_g = pure_mask_g if bool(pure_mask_g.any()) else cls_mask_g
                proto = feats_flat_gpu[use_mask_g].mean(dim=0)
                proto = proto / torch.linalg.norm(proto).clamp_min(1e-8)
                proto_list.append(proto)
            proto_mat_g = torch.stack(proto_list, dim=0)
            sims_g = feats_flat_gpu @ proto_mat_g.T
            compact_vals: List[float] = []
            margin_vals: List[float] = []
            for idx_c, cls_id in enumerate(sorted(present_classes)):
                cls_mask_g = hard_flat_gpu == cls_id
                cls_sims = sims_g[cls_mask_g]
                own_sim = cls_sims[:, idx_c]
                compact_vals.append(float(own_sim.mean().item()))
                if idx_c == 0:
                    other_sims = cls_sims[:, 1:]
                elif idx_c == len(present_classes) - 1:
                    other_sims = cls_sims[:, :-1]
                else:
                    other_sims = torch.cat([cls_sims[:, :idx_c], cls_sims[:, idx_c + 1 :]], dim=1)
                max_other = other_sims.max(dim=1).values
                margin_vals.append(float((own_sim - max_other).mean().item()))
            dino_compactness = float(np.mean(compact_vals))
            dino_proto_margin = float(np.mean(margin_vals))
            del purity_gpu, proto_mat_g, sims_g
        else:
            protos: Dict[int, np.ndarray] = {}
            for cls_id in present_classes:
                cls_mask = hard_flat == cls_id
                pure_mask = cls_mask & (purity_flat >= 0.65)
                use_mask = pure_mask if np.any(pure_mask) else cls_mask
                proto = np.mean(feats_flat[use_mask], axis=0)
                p_norm = float(np.linalg.norm(proto))
                protos[cls_id] = proto / max(p_norm, 1e-8)

            proto_cls_ids = sorted(protos.keys())
            proto_mat = np.stack([protos[c] for c in proto_cls_ids], axis=0)
            sims = feats_flat @ proto_mat.T

            compact_vals = []
            margin_vals = []
            for idx_c, cls_id in enumerate(proto_cls_ids):
                cls_mask = hard_flat == cls_id
                own_sim = sims[cls_mask, idx_c]
                compact_vals.append(float(np.mean(own_sim)))
                other_sims = np.delete(sims[cls_mask], idx_c, axis=1)
                max_other = np.max(other_sims, axis=1)
                margin_vals.append(float(np.mean(own_sim - max_other)))

            dino_compactness = float(np.mean(compact_vals))
            dino_proto_margin = float(np.mean(margin_vals))

        # 2. Boundary cosine distance jump vs nearby interior patch edges.
        b_dists: List[np.ndarray] = []
        i_dists: List[np.ndarray] = []
        for s_i in range(num_slices):
            hl = hard_grid[s_i]
            b_h = hl[:, :-1] != hl[:, 1:] if grid_w > 1 else np.empty((grid_h, 0), dtype=bool)
            b_v = hl[:-1, :] != hl[1:, :] if grid_h > 1 else np.empty((0, grid_w), dtype=bool)
            if not np.any(b_h) and not np.any(b_v):
                continue

            b_nodes = np.zeros((grid_h, grid_w), dtype=bool)
            if grid_w > 1:
                b_nodes[:, :-1] |= b_h
                b_nodes[:, 1:] |= b_h
                b_dists.append(edge_h_dist[s_i][b_h])
            if grid_h > 1:
                b_nodes[:-1, :] |= b_v
                b_nodes[1:, :] |= b_v
                b_dists.append(edge_v_dist[s_i][b_v])

            near_nodes = ndi.binary_dilation(b_nodes, iterations=2)
            if grid_w > 1:
                near_h = near_nodes[:, :-1] & near_nodes[:, 1:] & (~b_h)
                if np.any(near_h):
                    i_dists.append(edge_h_dist[s_i][near_h])
            if grid_h > 1:
                near_v = near_nodes[:-1, :] & near_nodes[1:, :] & (~b_v)
                if np.any(near_v):
                    i_dists.append(edge_v_dist[s_i][near_v])

        if b_dists and i_dists:
            b_mean = float(np.mean(np.concatenate(b_dists)))
            i_mean = float(np.mean(np.concatenate(i_dists)))
            dino_boundary_jump = b_mean - i_mean
        else:
            dino_boundary_jump = 0.0

        # 3. Spatial checkerboard CV Reverse Classification Accuracy (RCA).
        if use_gpu:
            import torch

            soft_flat_g = torch.from_numpy(np.ascontiguousarray(soft_flat)).to(torch_device)
            p_oof_g = torch.zeros((num_patches, num_classes), dtype=torch.float64, device=torch_device)
            covered_g = torch.zeros(num_patches, dtype=torch.bool, device=torch_device)
            for tr_mask, te_mask, x_tr, x_te, chol_l in fold_cache_gpu:
                rhs = x_tr.T @ soft_flat_g[tr_mask]
                weights = torch.cholesky_solve(rhs, chol_l, upper=False)
                p_oof_g[te_mask] = x_te @ weights
                covered_g[te_mask] = True

            if bool(covered_g.any()):
                pred_oof = (
                    torch.argmax(p_oof_g, dim=-1)
                    .reshape(num_slices, grid_h, grid_w)
                    .to(torch.uint8)
                    .cpu()
                    .numpy()
                )
                if is_multiclass:
                    dino_rca_dice, _ = multiclass_dice(
                        pred_oof, hard_grid, num_classes=num_classes, ignore_background=True
                    )
                else:
                    dino_rca_dice = dice_binary(pred_oof > 0, hard_grid > 0)
                idx_g = torch.arange(num_patches, device=torch_device)
                p_assigned = p_oof_g[idx_g, hard_flat_gpu]
                res_g = torch.clamp(1.0 - p_assigned, 0.0, 1.0)
                res_g = torch.where(covered_g, res_g, torch.zeros_like(res_g))
                res_map = res_g.reshape(num_slices, grid_h, grid_w).to(torch.float32).cpu().numpy()
            else:
                dino_rca_dice = 0.0
                res_map = np.zeros((num_slices, grid_h, grid_w), dtype=np.float32)
            del soft_flat_g, p_oof_g, covered_g, hard_flat_gpu
        else:
            p_oof = np.zeros((num_patches, num_classes), dtype=np.float64)
            covered = np.zeros(num_patches, dtype=bool)
            for tr_mask, te_mask, x_tr, x_te, cho in fold_cache:
                rhs = x_tr.T @ soft_flat[tr_mask]
                weights = scipy_linalg.cho_solve(cho, rhs, check_finite=False)
                p_oof[te_mask] = x_te @ weights
                covered[te_mask] = True

            if np.any(covered):
                pred_oof = np.argmax(p_oof, axis=-1).reshape(num_slices, grid_h, grid_w).astype(np.uint8)
                if is_multiclass:
                    dino_rca_dice, _ = multiclass_dice(
                        pred_oof, hard_grid, num_classes=num_classes, ignore_background=True
                    )
                else:
                    dino_rca_dice = dice_binary(pred_oof > 0, hard_grid > 0)
                p_assigned = p_oof[patch_row_idx, hard_flat]
                res_map = np.clip(1.0 - p_assigned, 0.0, 1.0).reshape(num_slices, grid_h, grid_w).astype(
                    np.float32
                )
                res_map[~covered.reshape(num_slices, grid_h, grid_w)] = 0.0
            else:
                dino_rca_dice = 0.0
                res_map = np.zeros((num_slices, grid_h, grid_w), dtype=np.float32)

        candidate_scores[name] = {
            "dino_compactness": dino_compactness,
            "dino_proto_margin": dino_proto_margin,
            "dino_boundary_jump": dino_boundary_jump,
            "dino_rca_dice": float(dino_rca_dice),
        }
        rca_residual_by_cand[name] = res_map
        residual_acc += res_map

    if use_gpu:
        del feats_flat_gpu, fold_cache_gpu

    mean_rca_residual = (residual_acc / float(len(names))).astype(np.float32)
    return DinoScoreResult(
        candidate_scores=candidate_scores,
        rca_residual_by_cand=rca_residual_by_cand,
        mean_rca_residual=mean_rca_residual,
    )


def save_npz_fast(
    path: Path | str,
    payload: Dict[str, np.ndarray],
    compress_level: int = 1,
) -> None:
    """Write a .npz archive with configurable zlib compress_level (0=stored, 1=fast, 6=default)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if compress_level <= 0:
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for key, arr in payload.items():
                with zf.open(f"{key}.npy", "w", force_zip64=True) as fh:
                    np_format.write_array(fh, np.asarray(arr), allow_pickle=False)
    else:
        with zipfile.ZipFile(
            out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=int(compress_level)
        ) as zf:
            for key, arr in payload.items():
                with zf.open(f"{key}.npy", "w", force_zip64=True) as fh:
                    np_format.write_array(fh, np.asarray(arr), allow_pickle=False)


def save_dino_cache(
    path: Path | str,
    patch_feats: np.ndarray,
    z_indices: Optional[np.ndarray] = None,
    compress_level: int = 1,
) -> None:
    """Save extracted DINOv2 patch features to .npz in float16."""
    payload: Dict[str, np.ndarray] = {
        "patch_feats": np.asarray(patch_feats, dtype=np.float16),
    }
    if z_indices is not None:
        payload["z_indices"] = np.asarray(z_indices, dtype=np.int32)
    save_npz_fast(path, payload, compress_level=compress_level)


def load_dino_cache(path: Path | str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load cached DINOv2 patch features as float32 (plus optional z_indices)."""
    with np.load(Path(path)) as data:
        feats = np.asarray(data["patch_feats"], dtype=np.float32)
        z_idx = np.asarray(data["z_indices"], dtype=np.int64) if "z_indices" in data else None
    return feats, z_idx


class DinoV2Extractor:
    """Optional GPU-accelerated frozen DINOv2 patch feature extractor (Layer B)."""

    def __init__(
        self,
        model_name: str = "dinov2_vitb14_reg",
        device: str = "auto",
        backend: str = "auto",
        local_weights: Optional[str | Path] = None,
    ) -> None:
        import torch

        self._torch = torch
        if device == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved = device
        self.device = torch.device(resolved)
        self.model_name = model_name
        self.patch_size = 14
        self.backend_used = ""
        self._num_prefix = 5
        self.model: Any = None

        self._load_model(model_name=model_name, backend=backend, local_weights=local_weights)
        self.model.eval()
        self.model.to(self.device)
        self._amp_dtype = torch.float16
        if self.device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(self.device)
            if major >= 8:
                self._amp_dtype = torch.bfloat16
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

    def _load_model(
        self,
        model_name: str,
        backend: str,
        local_weights: Optional[str | Path],
    ) -> None:
        torch = self._torch
        order = ["timm", "torch_hub", "transformers"] if backend == "auto" else [backend]
        errors: List[str] = []

        for b in order:
            try:
                if b == "timm":
                    import timm

                    timm_id = _TIMM_MODEL_MAP.get(model_name, model_name)
                    if local_weights is not None:
                        model = timm.create_model(
                            timm_id,
                            pretrained=False,
                            checkpoint_path=str(local_weights),
                            num_classes=0,
                            dynamic_img_size=True,
                        )
                    else:
                        model = timm.create_model(
                            timm_id,
                            pretrained=True,
                            num_classes=0,
                            dynamic_img_size=True,
                        )
                    self.model = model
                    self._num_prefix = int(getattr(model, "num_prefix_tokens", 5))
                    self.backend_used = f"timm:{timm_id}"
                    return

                if b == "torch_hub":
                    model = torch.hub.load("facebookresearch/dinov2", model_name)
                    if local_weights is not None:
                        state = torch.load(str(local_weights), map_location="cpu")
                        model.load_state_dict(state, strict=False)
                    self.model = model
                    self._num_prefix = 5 if "reg" in model_name else 1
                    self.backend_used = f"torch_hub:{model_name}"
                    return

                if b == "transformers":
                    from transformers import AutoModel

                    hf_id = str(local_weights) if local_weights is not None else _HF_MODEL_MAP.get(
                        model_name, model_name
                    )
                    model = AutoModel.from_pretrained(hf_id)
                    n_reg = int(getattr(model.config, "num_register_tokens", 0))
                    self.model = model
                    self._num_prefix = 1 + n_reg
                    self.backend_used = f"transformers:{hf_id}"
                    return

                raise ValueError(f"Unknown backend '{b}'.")
            except Exception as exc:  # pragma: no cover - fallback chain across installed libs
                errors.append(f"{b}: {exc}")

        raise RuntimeError(
            "Failed to load DINOv2 model across backends (" + " | ".join(errors) + ")"
        )

    def _round_to_patch(self, size: int) -> int:
        return max(self.patch_size, int(round(size / self.patch_size)) * self.patch_size)

    def _forward_patch_tokens(
        self,
        batch_tensor: Any,
        target_hw: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """Move batch to GPU, optionally resize on GPU, and return L2-normalized (B, Gh, Gw, D) float32."""
        torch = self._torch
        b_size = int(batch_tensor.shape[0])

        ctx = (
            torch.amp.autocast("cuda", dtype=self._amp_dtype)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with torch.inference_mode():
            x = batch_tensor.to(self.device, non_blocking=True)
            if target_hw is not None:
                x = torch.nn.functional.interpolate(
                    x, size=target_hw, mode="bilinear", align_corners=False, antialias=True
                )
            _, _, height, width = x.shape
            gh = height // self.patch_size
            gw = width // self.patch_size
            with ctx:
                if self.backend_used.startswith("timm:"):
                    tokens = self.model.forward_features(x)[:, self._num_prefix :, :]
                elif self.backend_used.startswith("torch_hub:"):
                    out = self.model.forward_features(x)
                    tokens = out["x_norm_patchtokens"]
                else:
                    out = self.model(pixel_values=x)
                    tokens = out.last_hidden_state[:, self._num_prefix :, :]

                tokens = torch.nn.functional.normalize(tokens.float(), dim=-1)
                grid = tokens.reshape(b_size, gh, gw, -1)
        return grid.cpu().numpy().astype(np.float32, copy=False)

    def _to_imagenet_tensor(self, arr_01: np.ndarray) -> Any:
        torch = self._torch
        t = torch.from_numpy(np.ascontiguousarray(arr_01, dtype=np.float32))
        mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        return (t - mean) / std

    def _prepare_2d_chw(self, img_2d: np.ndarray) -> np.ndarray:
        arr = np.asarray(img_2d, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[-1] in (3, 4):
            rgb = arr[..., :3]
            lo, hi = np.percentile(rgb, [1.0, 99.0])
            if hi <= lo:
                norm = np.zeros_like(rgb, dtype=np.float32)
            else:
                norm = np.clip((rgb - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0)
            return np.transpose(norm, (2, 0, 1))
        if arr.ndim == 3:
            arr = np.squeeze(arr)
        lo, hi = np.percentile(arr, [1.0, 99.0])
        if hi <= lo:
            norm = np.zeros_like(arr, dtype=np.float32)
        else:
            norm = np.clip((arr - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0)
        return np.repeat(norm[None, :, :], 3, axis=0)

    def extract_2d(self, img_2d: np.ndarray, long_side: int = 770) -> np.ndarray:
        """Extract L2-normalized DINOv2 patch grid (1, Gh, Gw, D) for a single 2D image."""
        chw = self._prepare_2d_chw(img_2d)[None, ...]
        _, _, h, w = chw.shape
        scale = float(self._round_to_patch(long_side)) / float(max(h, w))
        target_h = self._round_to_patch(int(round(h * scale)))
        target_w = self._round_to_patch(int(round(w * scale)))
        t = self._to_imagenet_tensor(chw)
        return self._forward_patch_tokens(t, target_hw=(target_h, target_w))

    def extract_2d_batch(
        self,
        imgs_2d: Sequence[np.ndarray],
        long_side: int = 770,
        batch_size: int = 64,
    ) -> List[np.ndarray]:
        """Extract DINOv2 patch grids for a sequence of 2D images grouped by aspect shape."""
        if not imgs_2d:
            return []
        groups: Dict[Tuple[int, int, int, int], List[int]] = {}
        prepared: List[np.ndarray] = []
        target_map: Dict[int, Tuple[int, int]] = {}
        for idx, img in enumerate(imgs_2d):
            chw = self._prepare_2d_chw(img)
            prepared.append(chw)
            _, h, w = chw.shape
            scale = float(self._round_to_patch(long_side)) / float(max(h, w))
            th = self._round_to_patch(int(round(h * scale)))
            tw = self._round_to_patch(int(round(w * scale)))
            target_map[idx] = (th, tw)
            groups.setdefault((h, w, th, tw), []).append(idx)

        outputs: List[Optional[np.ndarray]] = [None] * len(imgs_2d)
        for (_, _, th, tw), idxs in groups.items():
            for start in range(0, len(idxs), batch_size):
                sub_idxs = idxs[start : start + batch_size]
                batch_np = np.stack([prepared[i] for i in sub_idxs], axis=0)
                t = self._to_imagenet_tensor(batch_np)
                feats = self._forward_patch_tokens(t, target_hw=(th, tw))
                for k_i, orig_i in enumerate(sub_idxs):
                    outputs[orig_i] = feats[k_i : k_i + 1]
        return [o for o in outputs if o is not None]

    def extract_25d_slices(
        self,
        triplets: np.ndarray,
        target_size: int = 518,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Extract L2-normalized DINOv2 patch grids (S, Gh, Gw, D) from (S, 3, H, W) 2.5D triplets."""
        arr = np.asarray(triplets, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1] != 3:
            raise ValueError(f"Expected triplets of shape (S, 3, H, W), got {arr.shape}.")

        lo, hi = np.percentile(arr, [1.0, 99.0])
        if hi <= lo:
            norm = np.zeros_like(arr, dtype=np.float32)
        else:
            norm = np.clip((arr - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0)

        side = self._round_to_patch(target_size)
        out_batches: List[np.ndarray] = []
        for start in range(0, norm.shape[0], batch_size):
            batch = self._to_imagenet_tensor(norm[start : start + batch_size])
            out_batches.append(self._forward_patch_tokens(batch, target_hw=(side, side)))
        return np.concatenate(out_batches, axis=0)

    def extract_25d_volumes(
        self,
        volume_triplets: Sequence[np.ndarray],
        target_size: int = 518,
        batch_size: int = 128,
    ) -> List[np.ndarray]:
        """Extract DINOv2 patch grids for multiple 3D volumes in one GPU batch with per-volume norm."""
        if not volume_triplets:
            return []
        side = self._round_to_patch(target_size)
        groups: Dict[Tuple[int, int], List[Tuple[int, np.ndarray]]] = {}
        for idx, triplets in enumerate(volume_triplets):
            arr = np.asarray(triplets, dtype=np.float32)
            if arr.ndim != 4 or arr.shape[1] != 3:
                raise ValueError(f"Expected triplets of shape (S, 3, H, W), got {arr.shape}.")
            lo, hi = np.percentile(arr, [1.0, 99.0])
            if hi <= lo:
                norm = np.zeros_like(arr, dtype=np.float32)
            else:
                norm = np.clip((arr - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0)
            groups.setdefault((arr.shape[2], arr.shape[3]), []).append((idx, norm))

        outputs: List[Optional[np.ndarray]] = [None] * len(volume_triplets)
        for items in groups.values():
            norms = [n for _, n in items]
            counts = [n.shape[0] for n in norms]
            cat = np.concatenate(norms, axis=0)
            out_parts: List[np.ndarray] = []
            for start in range(0, cat.shape[0], batch_size):
                batch = self._to_imagenet_tensor(cat[start : start + batch_size])
                out_parts.append(self._forward_patch_tokens(batch, target_hw=(side, side)))
            all_feats = np.concatenate(out_parts, axis=0)
            cursor = 0
            for (orig_idx, _), cnt in zip(items, counts):
                outputs[orig_idx] = all_feats[cursor : cursor + cnt]
                cursor += cnt
        return [o for o in outputs if o is not None]
