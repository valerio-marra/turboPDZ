# Changelog

## Unreleased

- Isolate unsafe PDZ inputs during inference while preserving frozen HSC models.
  New fits select and save supported PCA bins independently in each training fold.
- Guard sigmaML against overflow and spuriously high reliability from
  out-of-range log errors. Credit to Priscila (@priscilagq-droid) for the fix.

## 0.1.0

- Installable library and parameterized notebook workflow for dataset preparation,
  zML training, OOF predictions, sigmaML training/calibration, and evaluation.
- Separate resumable Optuna searches, configurable features/objectives, and paired
  bootstrap intervals on saved predictions.
- Single-catalog diagnostics exported as PDF figures and CSV tables.
- Six frozen HSC-SSP PDR3 pipeline/layer bundles with verified manifests,
  independent applicability references, and sampled numerical validation.
- HSC recipes for reference bootstrap tables and search-pool sensitivity checks.
- NumPy 1.x-compatible HSC dependencies, with PyArrow 25.0.1 in the tested environment.
