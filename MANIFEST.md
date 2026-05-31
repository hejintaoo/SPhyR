# Review package manifest

## Core code

- `sphyr/model.py`: architecture components extracted from the reported
  SPhyR implementation.
- `sphyr/losses.py`: physics-guided loss terms, scattering-domain constraints
  and reduced-field diagnostic losses.

## Full experiment pipeline

- `scripts/train_2d3d_hybrid.py`: complete training, validation, checkpointing
  and evaluation script used for the manuscript experiments.
- `scripts/eval_checkpoint_on_manifest.py`: checkpoint evaluation utility.
- `scripts/convert_tuhh_link_to_dataset3d.py`: public TUHH dataset conversion.
- `scripts/build_field_label_registry.py`: reduced-field label registry builder.
- `scripts/build_multiport_fieldlabel_expanded_index.py`: multi-port
  field-label index expansion.

## Reported configuration

- `configs/launch_multiport_strong_port_material_20260520.ps1`: strong
  physics-guided training configuration used for the final Diff-Link model.

## Figure and analysis scripts

- `figure_scripts/`: selected scripts for the main manuscript tables and
  figures.
- `tools/`: original manuscript analysis and figure-generation utilities kept
  with their import paths for traceability.

These scripts reproduce representative tables/figures when supplied with the
corresponding processed datasets, checkpoints and generated field-label files.
