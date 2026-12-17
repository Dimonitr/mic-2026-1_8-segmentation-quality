#!/usr/bin/env python
"""Group Cryo-FIB GT images by physical lamella and assign leakage-free CV folds (CPU, ~5 min).

Why: the same lamella is imaged several times (different noise/brightness, small stage shifts) and
those repeats are spread over batch_01..07, so leave-one-batch-out still trains on near-copies of
held-out images. Here two images are linked when the shift-tolerant normalised cross-correlation of
their fine detail (high-pass, 256x384) exceeds --threshold; connected components = lamella groups;
groups are packed into --n-folds folds of similar size (largest first, deterministic).

Visual check: pairs at 0.30 and 0.45 were different lamellae, at 0.62 the same lamella (identical
debris). 0.5 errs on the side of merging (safe: merging only costs training diversity).

Output: splits/cryofib_lamella_groups.csv (sample_id, batch_id, lamella_group, cv_fold) + summary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from skimage.transform import resize  # noqa: E402

from segqual.data_loader import discover_dataset  # noqa: E402
from segqual.splits import CRYOFIB_GROUPS_CSV  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"


def similarity_matrix(paths, shape=(256, 384), sigma=4.0) -> np.ndarray:
    """Peak normalised cross-correlation over all translations of high-pass, Hann-windowed images."""
    h, w = shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    spectra = []
    for p in paths:
        im = np.squeeze(tifffile.imread(p)).astype(np.float32)
        if im.ndim == 3:
            im = im[..., :3].mean(-1)
        im = resize(im, shape, anti_aliasing=True)
        hp = (im - ndi.gaussian_filter(im, sigma)) * win
        hp -= hp.mean()
        hp /= np.linalg.norm(hp) + 1e-9
        spectra.append(np.fft.rfft2(hp, s=(2 * h, 2 * w)).astype(np.complex64))  # zero-pad: linear correlation
    F = np.asarray(spectra)
    n = len(F)
    S = np.eye(n, dtype=np.float32)
    for i in range(n - 1):
        cc = np.fft.irfft2(F[i][None] * np.conj(F[i + 1:]), s=(2 * h, 2 * w))
        S[i, i + 1:] = cc.reshape(len(cc), -1).max(1)
        S[i + 1:, i] = S[i, i + 1:]
    return S


def pack_folds(groups: pd.Series, n_folds: int) -> dict:
    """Largest group first into the currently smallest fold (ties: lowest fold index)."""
    sizes = groups.value_counts()
    first = pd.Series(groups.index, index=groups.to_numpy()).groupby(level=0).min()  # deterministic tie-break
    order = sorted(sizes.index, key=lambda g: (-sizes[g], first[g]))
    load = [0] * n_folds
    fold_of = {}
    for g in order:
        k = int(np.argmin(load))
        fold_of[g] = k
        load[k] += int(sizes[g])
    return fold_of


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--n-folds", type=int, default=7)
    ap.add_argument("--out", default=str(CRYOFIB_GROUPS_CSV))
    args = ap.parse_args()

    recs = sorted(discover_dataset("cryofib", args.data_root, gt_only=True), key=lambda r: r.sample_id)
    S = similarity_matrix([r.image_path for r in recs])
    n_comp, lab = connected_components((S > args.threshold) & ~np.eye(len(S), dtype=bool), directed=False)
    df = pd.DataFrame({"sample_id": [r.sample_id for r in recs], "batch_id": [str(r.batch_id) for r in recs],
                       "lamella_group": [f"lam{g:03d}" for g in lab]})
    fold_of = pack_folds(df.set_index("sample_id")["lamella_group"], args.n_folds)
    df["cv_fold"] = [f"lamfold_{fold_of[g]}" for g in df["lamella_group"]]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    sizes = df["lamella_group"].value_counts()
    cross = df.groupby("lamella_group")["batch_id"].nunique()
    print(f"{len(df)} images -> {n_comp} lamella groups (threshold {args.threshold}); "
          f"{(sizes > 1).sum()} groups with repeats cover {sizes[sizes > 1].sum()} images; "
          f"{(cross > 1).sum()} groups span >1 batch; largest group {sizes.max()}")
    print("fold sizes:", df["cv_fold"].value_counts().sort_index().to_dict())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
