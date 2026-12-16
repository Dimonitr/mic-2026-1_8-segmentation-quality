"""Unified dataset discovery and loading for Challenge 1.8 datasets."""

from __future__ import annotations

import csv
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import tifffile


@dataclass(frozen=True)
class SampleRecord:
    """Metadata descriptor for a single microscopy volume/image and its candidate masks."""

    dataset: str
    sample_id: str
    batch_id: Optional[str]
    is_multiclass: bool
    num_classes: int
    image_path: Path
    pred_paths: Dict[str, Path]
    gt_path: Optional[Path] = None
    gt_slot: Optional[str] = None
    slot_sources: Optional[Dict[str, str]] = None


def _discover_volume_dataset(
    dataset_name: str,
    base_dir: Path,
    img_glob: str,
    gt_suffix: str,
    gt_only: bool,
) -> List[SampleRecord]:
    """Discover 3D volume samples (CryoET or sCT) sharing image/segmentations/sample_groundtruth layout."""
    image_dir = base_dir / "image"
    seg_dir = base_dir / "segmentations"
    gt_dir = base_dir / "sample_groundtruth"

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not seg_dir.is_dir():
        raise FileNotFoundError(f"Segmentations directory not found: {seg_dir}")

    seg_by_sample: Dict[str, Dict[str, Path]] = {}
    for seg_path in sorted(seg_dir.glob("*.tif*")):
        stem = seg_path.stem
        if "_pred_" not in stem:
            continue
        sample_id, pred_num = stem.split("_pred_", 1)
        pred_key = f"pred_{pred_num}"
        seg_by_sample.setdefault(sample_id, {})[pred_key] = seg_path

    records: List[SampleRecord] = []
    for img_path in sorted(image_dir.glob(img_glob)):
        sample_id = img_path.stem
        gt_candidate = gt_dir / f"{sample_id}{gt_suffix}"
        gt_path = gt_candidate if gt_candidate.is_file() else None
        if gt_only and gt_path is None:
            continue

        pred_paths = dict(sorted(seg_by_sample.get(sample_id, {}).items()))
        if not pred_paths:
            raise FileNotFoundError(
                f"No segmentation predictions found for {dataset_name} sample '{sample_id}' in {seg_dir}"
            )

        records.append(
            SampleRecord(
                dataset=dataset_name,
                sample_id=sample_id,
                batch_id=None,
                is_multiclass=False,
                num_classes=2,
                image_path=img_path,
                pred_paths=pred_paths,
                gt_path=gt_path,
                gt_slot=None,
                slot_sources=None,
            )
        )

    return records


def discover_cryoet(data_root: Path | str, gt_only: bool = False) -> List[SampleRecord]:
    """Discover Cryo-ET synaptic vesicle tomograms (Zenodo 24830753)."""
    base_dir = Path(data_root) / "24830753_CryoET_Synaptic_Vesicle" / "CryoET_Synaptic_Vesicle"
    return _discover_volume_dataset(
        dataset_name="cryoet",
        base_dir=base_dir,
        img_glob="CryoET*.tiff",
        gt_suffix="_gt.tiff",
        gt_only=gt_only,
    )


def discover_sct(data_root: Path | str, gt_only: bool = False) -> List[SampleRecord]:
    """Discover Synchrotron-CT human placenta volumes (Zenodo 24831145)."""
    base_dir = Path(data_root) / "24831145_SynchrotronCT_Placenta" / "Hackathon"
    return _discover_volume_dataset(
        dataset_name="sct",
        base_dir=base_dir,
        img_glob="WL*.tif",
        gt_suffix="_gt.tif",
        gt_only=gt_only,
    )


def _resolve_cryofib_relpath(base_dir: Path, csv_relpath: str) -> Path:
    """Resolve CSV paths (which have a leading 'data/' prefix) against base_dir."""
    rel = csv_relpath.strip().replace("\\", "/")
    if rel.startswith("data/"):
        rel = rel[len("data/") :]
    return base_dir / Path(rel)


def cryofib_base_dir(data_root: Path | str) -> Path:
    """Return the Cryo-FIB base directory (the one holding data.csv).

    Accepts either the challenge data root (containing ``24786597_CryoFIB_Lamella``)
    or a directory that directly contains ``data.csv`` (e.g. the organizers' held-out set).
    """
    root = Path(data_root)
    nested = root / "24786597_CryoFIB_Lamella"
    if (nested / "data.csv").is_file():
        return nested
    return root


def discover_cryofib(
    data_root: Path | str, gt_only: bool = False, require_key: bool = False
) -> List[SampleRecord]:
    """Discover 2D Cryo-FIB lamella SEM images and their shuffled labels (Zenodo 24786597).

    ``key.csv`` is optional so that held-out evaluation sets (no key) can be scored;
    pass ``require_key=True`` to enforce it.
    """
    base_dir = cryofib_base_dir(data_root)
    data_csv = base_dir / "data.csv"
    key_csv = base_dir / "key.csv"

    if not data_csv.is_file():
        raise FileNotFoundError(f"data.csv not found: {data_csv}")
    if require_key and not key_csv.is_file():
        raise FileNotFoundError(f"key.csv not found: {key_csv}")

    key_by_id: Dict[str, Dict[str, str]] = {}
    if key_csv.is_file():
        with key_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key_by_id[row["image_id"]] = {
                    s: row[s].strip() for s in ("A", "B", "C", "D") if row.get(s)
                }

    records: List[SampleRecord] = []
    with data_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sample_id = row["image_id"].strip()
            img_path = _resolve_cryofib_relpath(base_dir, row["image"])
            if not img_path.is_file():
                raise FileNotFoundError(f"CryoFIB image missing: {img_path}")

            pred_paths: Dict[str, Path] = {}
            for slot in ("A", "B", "C", "D"):
                rel = (row.get(f"label_{slot}") or "").strip()
                if not rel:
                    continue  # "up to 4" candidates per image
                lbl_path = _resolve_cryofib_relpath(base_dir, rel)
                if not lbl_path.is_file():
                    raise FileNotFoundError(f"CryoFIB label missing: {lbl_path}")
                pred_paths[slot] = lbl_path

            slot_sources = key_by_id.get(sample_id)
            gt_slot: Optional[str] = None
            gt_path: Optional[Path] = None
            if slot_sources is not None:
                proof_slots = [s for s, src in slot_sources.items() if src == "proofread"]
                if len(proof_slots) != 1:
                    raise ValueError(
                        f"Expected exactly 1 proofread slot for {sample_id}, found {proof_slots}"
                    )
                gt_slot = proof_slots[0]
                gt_path = pred_paths[gt_slot]

            match = re.search(r"(batch_\d+)", row["image"])
            batch_id = match.group(1) if match else None
            if gt_only and gt_path is None:
                continue

            records.append(
                SampleRecord(
                    dataset="cryofib",
                    sample_id=sample_id,
                    batch_id=batch_id,
                    is_multiclass=True,
                    num_classes=5,
                    image_path=img_path,
                    pred_paths=pred_paths,
                    gt_path=gt_path,
                    gt_slot=gt_slot,
                    slot_sources=slot_sources,
                )
            )

    return records


def discover_dataset(name: str, data_root: Path | str, gt_only: bool = False) -> List[SampleRecord]:
    """Discover sample records for one of 'cryoet', 'sct', or 'cryofib'."""
    key = name.strip().lower()
    if key == "cryoet":
        return discover_cryoet(data_root, gt_only=gt_only)
    if key == "sct":
        return discover_sct(data_root, gt_only=gt_only)
    if key == "cryofib":
        return discover_cryofib(data_root, gt_only=gt_only)
    raise ValueError(f"Unknown dataset '{name}'. Expected one of: cryoet, sct, cryofib.")


def _normalize_mask(arr: np.ndarray, is_multiclass: bool) -> np.ndarray:
    """Convert raw TIFF array into compact uint8 mask without altering multiclass IDs."""
    arr = np.squeeze(arr)
    if is_multiclass:
        return arr.astype(np.uint8, copy=False)
    return (arr > 0).astype(np.uint8)


def _read_and_normalize_mask(path: Path, is_multiclass: bool) -> np.ndarray:
    return _normalize_mask(tifffile.imread(path), is_multiclass)


def load_sample(
    record: SampleRecord, load_image: bool = False, num_workers: int = 1
) -> Tuple[Optional[np.ndarray], Dict[str, np.ndarray], Optional[np.ndarray]]:
    """Load candidate prediction masks (and optionally raw image / GT) for a sample."""
    image: Optional[np.ndarray] = None
    if load_image:
        image = tifffile.imread(record.image_path)

    pred_items = list(record.pred_paths.items())
    if num_workers > 1 and len(pred_items) > 1:
        max_w = min(num_workers, len(pred_items))
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            loaded_list = list(
                pool.map(
                    lambda item: _read_and_normalize_mask(item[1], record.is_multiclass),
                    pred_items,
                )
            )
        raw_preds = [(name, mask) for (name, _), mask in zip(pred_items, loaded_list)]
    else:
        raw_preds = [
            (name, _read_and_normalize_mask(path, record.is_multiclass))
            for name, path in pred_items
        ]

    preds: Dict[str, np.ndarray] = {}
    ref_shape: Optional[Tuple[int, ...]] = None
    for name, mask in raw_preds:
        if ref_shape is None:
            ref_shape = mask.shape
        elif mask.shape != ref_shape:
            raise ValueError(
                f"Shape mismatch in {record.dataset}/{record.sample_id} pred '{name}': "
                f"got {mask.shape}, expected {ref_shape}"
            )
        preds[name] = mask

    gt: Optional[np.ndarray] = None
    if record.gt_path is not None:
        if record.gt_slot is not None and record.gt_slot in preds:
            gt = preds[record.gt_slot]
        else:
            gt = _normalize_mask(tifffile.imread(record.gt_path), record.is_multiclass)
            if ref_shape is not None and gt.shape != ref_shape:
                raise ValueError(
                    f"GT shape mismatch in {record.dataset}/{record.sample_id}: "
                    f"got {gt.shape}, expected {ref_shape}"
                )

    return image, preds, gt


def load_mid_slice(image_path: Path | str) -> np.ndarray:
    """Load a 2D image or just the middle Z-slice of a 3D TIFF without reading the whole volume."""
    with tifffile.TiffFile(image_path) as tif:
        n_pages = len(tif.pages)
        if n_pages > 1:
            return np.asarray(tif.pages[n_pages // 2].asarray())
        arr = np.asarray(tif.pages[0].asarray())
        if arr.ndim == 3:
            return arr[arr.shape[0] // 2]
        return arr


def select_informative_z_indices(fg_union_mask: np.ndarray, n_slices: int = 16) -> np.ndarray:
    """Select evenly spaced Z-slice indices containing candidate foreground (never uses GT)."""
    if fg_union_mask.ndim != 3:
        raise ValueError(f"Expected 3D (Z, H, W) mask, got shape {fg_union_mask.shape}.")
    if n_slices <= 0:
        raise ValueError(f"n_slices must be positive, got {n_slices}.")

    z_dim = fg_union_mask.shape[0]
    fg_z = np.flatnonzero(fg_union_mask.any(axis=(1, 2)))
    if len(fg_z) == 0:
        k = min(n_slices, z_dim)
        return np.unique(np.linspace(0, z_dim - 1, k, dtype=int))

    k = min(n_slices, len(fg_z))
    pos = np.linspace(0, len(fg_z) - 1, k, dtype=int)
    return np.unique(fg_z[pos])


def load_sampled_slices(image_path: Path | str, z_indices: Sequence[int]) -> np.ndarray:
    """Load only requested Z-slices from a 2D/3D TIFF without materializing multi-page volumes."""
    req = [int(z) for z in z_indices]
    if not req:
        raise ValueError("z_indices must be non-empty.")

    with tifffile.TiffFile(image_path) as tif:
        n_pages = len(tif.pages)
        if n_pages > 1:
            clamped = [max(0, min(n_pages - 1, z)) for z in req]
            unique_z = sorted(set(clamped))
            cache = {z: np.squeeze(np.asarray(tif.pages[z].asarray())) for z in unique_z}
            return np.stack([cache[z] for z in clamped], axis=0)

        arr = np.squeeze(np.asarray(tif.pages[0].asarray()))
        if arr.ndim == 2:
            return np.stack([arr for _ in req], axis=0)
        if arr.ndim == 3:
            z_dim = arr.shape[0]
            clamped = [max(0, min(z_dim - 1, z)) for z in req]
            return np.asarray(arr[clamped])
        raise ValueError(f"Unsupported image dimensions {arr.shape} in {image_path}")


def load_25d_slice_triplets(image_path: Path | str, z_indices: Sequence[int]) -> np.ndarray:
    """Load [z-1, z, z+1] clamped 2.5D slice triplets of shape (S, 3, H, W)."""
    req = [int(z) for z in z_indices]
    if not req:
        raise ValueError("z_indices must be non-empty.")

    flat_indices: List[int] = []
    for z in req:
        flat_indices.extend((z - 1, z, z + 1))

    slices = load_sampled_slices(image_path, flat_indices)
    return slices.reshape(len(req), 3, slices.shape[1], slices.shape[2])
