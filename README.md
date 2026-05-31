# SPhyR review code package

This repository contains the review-release implementation of **SPhyR**, a
physics-guided framework for layer-resolved internal-field reconstruction in
multilayer PCB interconnects conditioned on known geometry, ports, material
descriptors and multi-frequency S-parameters.

The code is organized for peer review. It separates the core model components
from the full research training pipeline used to generate the manuscript
results.

## Repository layout

```text
sphyr/
  model.py      Core SPhyR architecture: 2D FNO local prior, layer tokens,
                cross-layer Transformer propagation and spatial refinement.
  losses.py     Physics-guided loss terms and diagnostic constraints.

scripts/
  train_2d3d_hybrid.py
                Full training and evaluation pipeline used for the reported
                experiments.
  field_label_registry.py
                Field-label lookup and CST reduced-field reference utilities.
  convert_tuhh_link_to_dataset3d.py
                TUHH benchmark preprocessing utilities.
  build_field_label_registry.py
  build_multiport_fieldlabel_expanded_index.py
  eval_checkpoint_on_manifest.py

configs/
  launch_multiport_strong_port_material_20260520.ps1
                Reported strong-constraint training configuration.

figure_scripts/
  Scripts used to reproduce representative manuscript tables and figures.

tools/
  Original manuscript analysis and figure-generation utilities retained for
  traceability. The top-level `train_2d3d_hybrid.py` and
  `field_label_registry.py` copies are provided so these utilities keep their
  original import paths.
```

## Data

The public board geometry, material, stack-up, port and multi-frequency
S-parameter data should be obtained from the original TUHH SI/PI-Database
families:

- `Universal-Diff-SI-Link-10MAY2024`
- `Universal-Diff-SI-Array-10MAY2024`
- `Universal-SE-SI-Array-10MAY2024`

Layer-resolved reduced-field references used for sparse supervision were
generated in this work using CST full-wave simulations. These generated field
labels and large intermediate files are not included in this lightweight review
repository. The scripts in `scripts/` document the conversion and registry
format used by the experiments.

## Environment

The experiments were implemented in PyTorch. A minimal Python environment can
be created with:

```bash
pip install -r requirements.txt
```

GPU execution is recommended for training. CPU execution is sufficient for
import checks and small model construction.

## Quick import check

```bash
python - <<'PY'
from sphyr import TwoDThreeDInverseModel

model = TwoDThreeDInverseModel(
    max_target_dim=32,
    max_layers=4,
    token_dim=32,
    transformer_heads=4,
    transformer_layers=1,
    hidden_dim=64,
    prior_width=16,
    prior_modes=4,
    freq_embed_dim=16,
    predict_s=True,
)
print(type(model).__name__)
PY
```

## Reproducing reported training runs

The complete research training entry point is available both at the repository
root and under `scripts/`:

```bash
python train_2d3d_hybrid.py --help
```

The reported strong-constraint Diff-Link training configuration is recorded in:

```text
configs/launch_multiport_strong_port_material_20260520.ps1
```

Paths in the configuration file should be adjusted to the local locations of
the TUHH datasets and generated CST reduced-field references.

## Notes for reviewers

This review package intentionally excludes large datasets, checkpoints,
rendered figures and CST project files. It contains:

1. the core SPhyR implementation;
2. the physics-guided loss definitions;
3. the full training/evaluation script used in the reported experiments;
4. preprocessing and figure-generation scripts needed to trace the reported
   results.

The final public archive will replace local paths in the configuration files
with documented placeholders and will include checksums/manifests for generated
field-label subsets.
