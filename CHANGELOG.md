# Changelog

All notable changes to this repository are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No release
has been tagged yet; entries below are dated by when they landed on `main`.

## [Unreleased]

### Added

- `check_pilot_results.py`: standard-library-only integrity check of the
  recorded pilot JSON against the manifest (split counts, duplicate
  paths, label range, split independence, coverage / selective-risk /
  mean-views formulas), with temporary-fixture tests; wired into the
  existing `verify.yml` workflow.
- `LICENSE` (MIT, copyright OYOLO) covering the code only; the paper,
  images, and model weights are not licensed under it.

### Changed

- `CITATION.cff` no longer lists a `preferred-citation` author block;
  the DOI (https://doi.org/10.1007/978-981-95-0129-8_24) is the citation
  entry point for the conference paper.
- README/REPRODUCIBILITY now state both acceptance counts explicitly:
  251/252/252 accepted at the frozen calibration thresholds versus
  44/44/43 errors among the fixed 244 at matched coverage (a one-image
  difference, not evidence of superiority).

### Added (earlier, unreleased)

- Issue templates (bug report, feature request) and a pull request template.
- CI status badge in `README.md` for the existing `verify.yml` workflow.
- This changelog, in preparation for a first tagged release.

## 2026-12-26

### Changed

- `README.md` now explicitly separates the paper-reported ImageNet table
  (transcription check only) from the clean-image ResNet-50 pilot, including
  the coverage-versus-target caveat and the note that the matched-coverage
  difference (43 vs. 44 of 244) is one image and not significant.

### Added

- `REPRODUCIBILITY.md` (protocols, recorded environment, caveats),
  `CONTRIBUTING.md`, and unpinned `requirements.txt` for the pilot
  (torch/torchvision/Pillow; recorded pilot versions noted, Pillow version
  unrecorded).

## 2026-12-07

### Added

- ResNet-50 selective-classification pilot (`evaluate_resnet50.py`) with
  manifest, recorded output, and automated checks. The pilot uses clean
  images, is not part of the paper, and does not evaluate the LMMMO attack.
- Paper-reported ImageNet results for the six classifiers
  (`results/imagenet_lmmmo.csv`) with an offline transcription checker
  (`check_reported_metrics.py`, Python standard library only).
- Citation metadata (`CITATION.cff`) for the ICCNC 2025 paper.
