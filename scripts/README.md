# Scripts

This folder contains the full research pipeline used for the reported SPhyR
experiments. The main entry point is:

```bash
python train_2d3d_hybrid.py --help
```

The training script contains the exact argument parser, dataset loading,
field-label expansion, loss weighting, validation and checkpoint-selection
logic used during the manuscript experiments. The `sphyr/` package at the root
of the repository provides a cleaner importable view of the core architecture
and physics-guided losses.

Large datasets, CST projects, checkpoints and rendered figures are intentionally
not included in the review code package.
