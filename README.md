# MIC Hackathon 2026 — Challenge 1.8: Segmentation Quality Assessment Without Ground Truth

Unsupervised quality assessment, ranking, spatial error mapping, and expert-review prioritization across three microscopy segmentation datasets:

1. **Cryo-ET Synaptic Vesicles** (Zenodo `24830753`): 47 3D tomograms × 8 predictions (+ 5 ground truths).
2. **Synchrotron-CT Human Placenta** (Zenodo `24831145`): 20 3D volumes × 10 predictions (+ 2 ground truths).
3. **Cryo-FIB Lamella Milling** (Zenodo `24786597`): 169 2D SEM images × 4 multi-class masks (3 models + 1 human proofread).

## Environment

Uses the `hackathon` Conda environment:
```powershell
C:\Users\dimon\miniconda3\envs\hackathon\python.exe scripts/run_phase1.py
```

## Branching Policy

- `main`: stable milestone releases only (merged upon agreement).
- Development branches (e.g. `phase1-consensus-baseline`): active development and experiments.
