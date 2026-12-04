# SPhyR | physics-guided framework for layer-resolved internal-field reconstruction in multilayer PCB interconnects
<img width="1774" height="887" alt="SPhyR多层互连电磁场重构架构图" src="https://github.com/user-attachments/assets/a44044ad-6648-4b48-8c21-f5d51f5c7332" />
This repository contains the review-release implementation of **SPhyR**, a
physics-guided framework for layer-resolved internal-field reconstruction in
multilayer PCB interconnects  conditioned on known geometry, ports, material
descriptors and multi-frequency S-parameters.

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
  convert_tuhh_link_to_dataset3d.py
                TUHH benchmark preprocessing utilities.
  build_multiport_fieldlabel_expanded_index.py
  eval_checkpoint_on_manifest.py

configs/
  launch_multiport_strong_port_material_20260520.ps1
                Reported strong-constraint training configuration.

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


