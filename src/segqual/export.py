"""Challenge deliverable exporter: per-ROI rankings as CSVs with a single ``file`` column.

Organizer spec (Q&A): "a ranked list of the segmentation variants for each ROI ... The csv
file should only contain 'file' column header", higher quality first.

We write both readings of the spec:
  * ``<dataset>_ranking.csv``      -- one file, ROIs in sorted order, each ROI's candidates best->worst.
  * ``<dataset>/<ROI>.csv``        -- one file per ROI, best->worst.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd

from .data_loader import SampleRecord


def candidate_file_names(records: Iterable[SampleRecord]) -> Dict[Tuple[str, str], str]:
    """Map (sample_id, candidate) -> submitted file name.

    3D datasets use the TIFF basename (e.g. ``CryoET001_pred_326.tif``), which is unique.
    Cryo-FIB label basenames repeat across slots (``sem-A_labels/img_0001.tif``), so we use the
    path relative to the dataset directory (as listed in ``data.csv`` without its ``data/`` prefix).
    """
    out: Dict[Tuple[str, str], str] = {}
    for rec in records:
        for cand, path in rec.pred_paths.items():
            if rec.dataset == "cryofib":
                name = _cryofib_relpath(path)
            else:
                name = path.name
            out[(rec.sample_id, cand)] = name
    return out


def _cryofib_relpath(path: Path) -> str:
    parts = path.parts
    if "hackathon" in parts:
        return "/".join(parts[parts.index("hackathon") :])
    return path.name


def rank_within_roi(
    df: pd.DataFrame, score_col: str, file_col: str = "file", roi_col: str = "sample_id"
) -> pd.DataFrame:
    """Sort candidates best->worst inside each ROI; ties broken deterministically by file name."""
    if df[score_col].isna().any():
        bad = df.loc[df[score_col].isna(), [roi_col, file_col]].head().to_dict("records")
        raise ValueError(f"NaN scores in '{score_col}', e.g. {bad}")
    ordered = df.sort_values([roi_col, score_col, file_col], ascending=[True, False, True], kind="mergesort")
    ordered = ordered.copy()
    ordered["rank"] = ordered.groupby(roi_col, sort=False).cumcount() + 1
    return ordered


def _write_file_csv(path: Path, files: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file"])
        for name in files:
            w.writerow([name])


def export_rankings(
    df: pd.DataFrame,
    score_col: str,
    dataset: str,
    out_dir: Path | str,
    file_col: str = "file",
    roi_col: str = "sample_id",
) -> Dict[str, Path]:
    """Write combined and per-ROI ``file``-only ranking CSVs; returns written paths."""
    out_dir = Path(out_dir)
    ordered = rank_within_roi(df, score_col, file_col=file_col, roi_col=roi_col)
    combined = out_dir / f"{dataset}_ranking.csv"
    _write_file_csv(combined, ordered[file_col].tolist())
    written = {"combined": combined}
    for roi, grp in ordered.groupby(roi_col, sort=True):
        p = out_dir / dataset / f"{roi}.csv"
        _write_file_csv(p, grp[file_col].tolist())
    written["per_roi_dir"] = out_dir / dataset
    # Human-readable companion with scores (not part of the submission format).
    ordered[[roi_col, "rank", file_col, score_col]].to_csv(
        out_dir / f"{dataset}_ranking_with_scores.csv", index=False
    )
    return written
