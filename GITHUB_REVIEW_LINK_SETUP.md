# Private GitHub Review Link Setup

This directory contains a curated review package for the SPhyR implementation. It is intended for peer review, not as a raw dump of the full working directory.

## Recommended repository settings

- Repository visibility: `private`
- Suggested repository name: `sphyr-review-code`
- Contents to upload: all files in this directory
- Data policy: do not upload third-party benchmark datasets or large generated field-label arrays. Reviewers should obtain public benchmark data from the original source, and project-specific CST-derived references can be shared separately if allowed by the submission policy.

## Option A: GitHub website

1. Create a new private repository on GitHub.
2. Upload the contents of this directory, or upload `release/sphyr_review_package_20260531.zip`.
3. In the repository settings, enable a private reviewer access link if supported by the journal workflow, or invite the journal/editorial review account as a collaborator.
4. Replace `[private review link]` in the manuscript with the generated private review URL.

## Option B: GitHub CLI

Install and authenticate GitHub CLI, then run the following commands from this directory:

```powershell
git init
git add .
git commit -m "Initial SPhyR review code package"
gh repo create sphyr-review-code --private --source . --remote origin --push
gh repo view sphyr-review-code --json url -q .url
```

## Code availability text before the private link is available

The core PyTorch implementation of SPhyR, together with scripts for data preprocessing, model training, evaluation, ablation analysis, cross-family transfer and figure generation, will be made available in a curated public repository upon publication. A private review link to the code repository will be provided during peer review. The repository will include the model definition, loss functions, configuration files and scripts required to reproduce the reported experiments, excluding third-party benchmark data that should be obtained from the original TUHH SI/PI-Database.

## Code availability text after the private link is available

The core PyTorch implementation of SPhyR, together with scripts for data preprocessing, model training, evaluation, ablation analysis, cross-family transfer and figure generation, is available in a private review repository at [private review link]. The repository includes the model definition, loss functions, configuration files and scripts required to reproduce the reported experiments, excluding third-party benchmark data that should be obtained from the original TUHH SI/PI-Database. A public archival repository will be released upon publication.
