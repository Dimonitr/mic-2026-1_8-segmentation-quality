"""Cross-validation groups.

3D datasets: one group per volume (sample_id).
Cryo-FIB: one group per *physical lamella*, packed into folds (splits/cryofib_lamella_groups.csv,
made by scripts/make_cryofib_groups.py). The original batch_01..07 are NOT independent: the same
lamella is imaged several times and the repeats are spread over batches, so leave-one-batch-out
leaks near-copies of held-out images into training.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict

import pandas as pd

CRYOFIB_GROUPS_CSV = Path(__file__).resolve().parents[2] / "splits" / "cryofib_lamella_groups.csv"


@lru_cache(maxsize=4)
def cryofib_cv_folds(path: str = str(CRYOFIB_GROUPS_CSV)) -> Dict[str, str]:
    """sample_id -> cv_fold for the Cryo-FIB GT images."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/make_cryofib_groups.py")
    df = pd.read_csv(p, dtype=str)
    return dict(zip(df["sample_id"], df["cv_fold"]))


def cv_group(dataset: str, sample_id: str) -> str:
    """Held-out unit of a GT sample."""
    if dataset == "cryofib":
        folds = cryofib_cv_folds()
        if sample_id not in folds:
            raise KeyError(f"Cryo-FIB GT sample {sample_id} has no lamella fold in {CRYOFIB_GROUPS_CSV}")
        return folds[sample_id]
    return str(sample_id)


def add_cv_group_column(df: pd.DataFrame, col: str = "cv_group") -> pd.DataFrame:
    """Add the held-out unit for GT rows (NaN for unlabeled rows)."""
    out = df.copy()
    gt = out["gt_dice"].notna() if "gt_dice" in out else pd.Series(True, index=out.index)
    out[col] = pd.NA
    out.loc[gt, col] = [cv_group(d, s) for d, s in zip(out.loc[gt, "dataset"], out.loc[gt, "sample_id"])]
    return out
