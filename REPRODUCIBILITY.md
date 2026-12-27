# Reproducibility

This repository contains two separate things. They use different data,
different models, and different protocols, and neither one reproduces the
other:

1. **Paper-reported results** — values transcribed from the conference
   paper's ImageNet tables (six classifiers), plus an offline checker that
   verifies the transcribed means.
2. **ResNet-50 selective-classification pilot** — a small, later experiment
   on clean (non-adversarial) images that is not part of the paper and does
   not evaluate the LMMMO attack.

## 1. Paper-reported results (transcription check only)

`results/imagenet_lmmmo.csv` records the six ImageNet classifier rows for
LMMMO from Tables 2 and 3 of the paper (ShuffleNetV2, MobileNetV2,
VGG16_BN, ResNet50, RepVGG-A0, ResNet101). ASR is a fraction; L2 and LPIPS
use the paper's scales.

```sh
python check_reported_metrics.py
```

The checker uses only the Python standard library, needs no downloads, and
recomputes the unweighted means from the transcribed rows:

| Metric | Reported mean |
| --- | ---: |
| ASR | 0.989 |
| L2 | 0.234 |
| LPIPS | 0.342 |

What this does **not** do: it does not re-run the attack, regenerate
adversarial examples, or verify the underlying experiments. The manuscript
describes a random sample of 100 ImageNet validation classes with 10 images
per class, resized to 299 × 299, but the original sample IDs, sampling
seed, and exact checkpoint revisions remain unverified, so the paper's
experiments cannot be re-run from this repository alone. The checker only
confirms that the transcribed rows average to the reported means.

## 2. ResNet-50 selective-classification pilot (clean images)

The pilot asks a narrower question: on clean images, does reviewing
low-confidence predictions with two fixed diagonal crops (each covering
80% of the image width and height) improve selective-classification risk
compared with confidence-only acceptance? All policies retain the original
candidate class; review only changes the acceptance score.

### Data and protocol

- [`results/resnet50_imagenet_pilot_manifest.csv`](results/resnet50_imagenet_pilot_manifest.csv)
  lists 256 classes sampled with seed `20261207` from the ILSVRC2012
  validation set. Each class contributes one calibration image and a
  different test image (256 calibration + 256 test). Labels were checked
  against the ILSVRC2012 devkit.
- ImageNet images are **not** included in this repository. You need your
  own ILSVRC2012 copy with `val/<WNID>/` directories containing the
  original validation filenames, obtained under ImageNet's terms.
- Model: public TorchVision `ResNet50_Weights.IMAGENET1K_V1` checkpoint
  with its standard preprocessing. This is the pilot's own checkpoint and
  preprocessing protocol, not the paper's setup.
- Calibration sets a target coverage of 95% and a target staged review
  rate of 30%; thresholds are then frozen for the test split. Calibrated
  cutoffs include exact score ties.

### Environment

Dependencies are listed unpinned in [`requirements.txt`](requirements.txt)
because the correct PyTorch/TorchVision build depends on your platform and
CUDA version; install a compatible pair. The recorded pilot run
([`results/resnet50_imagenet_pilot.json`](results/resnet50_imagenet_pilot.json))
used:

| Component | Recorded value |
| --- | --- |
| torch | `2.6.0+cu124` |
| torchvision | `0.21.0+cu124` |
| weights | `ResNet50_Weights.IMAGENET1K_V1` |
| device | CUDA (NVIDIA GeForce RTX 4070 Ti SUPER) |
| Pillow | version not recorded |

CUDA is optional; `--device cpu` works and is slower. Exact bitwise
agreement across different torch/torchvision builds or devices is not
guaranteed.

### Run

```sh
pip install -r requirements.txt
python evaluate_resnet50.py results/resnet50_imagenet_pilot_manifest.csv --image-root path/to/ILSVRC2012
```

For a custom CSV, use `path,class_index,split` with zero-based TorchVision
category indices and a split of `calibration` or `test`. Image paths can be
absolute or relative to `--image-root` (default: the manifest directory).
See `python evaluate_resnet50.py --help` for coverage, review-rate, and
device options.

### Recorded results and how to read them

| Policy | Test coverage | Test risk | Extra review | Mean model views | Risk at matched coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Confidence only | 98.05% | 19.12% | 0% | 1.00 | 44/244 (18.03%) |
| Review every image | 98.44% | 18.65% | 100% | 3.00 | 44/244 (18.03%) |
| Staged review | 98.44% | 18.65% | 22.27% | 1.45 | 43/244 (17.62%) |

Caveats that are part of the result, not footnotes to ignore:

- **Coverage overshot the target.** Test coverage was 98.05–98.44%
  against a 95% calibration target. Thresholds calibrated on 256 images
  (with ties included at the cutoff) do not transfer exactly to a
  256-image test split, so the calibrated-coverage risk numbers are not
  measured at 95% coverage.
- **The matched-coverage difference is one image and is not
  significant.** The last column ranks test scores and accepts exactly
  244 of 256 samples under each policy. Staged review made 43 errors
  among the accepted 244 versus 44 for both other policies — a single
  image. That is well within noise for a pilot of this size and should
  not be read as evidence that staged review is better.
- **Two acceptance counts, two questions.** At the frozen calibration
  thresholds the policies accept 251, 252, and 252 of 256 test images.
  The matched-coverage column instead accepts exactly 244 under each
  policy by rank. The aggregate JSON holds only totals, so per-image
  paired outcomes cannot be reconstructed from it; no paired test,
  interval, or significance claim is made.
- **Clean images only.** The pilot says nothing about adversarial
  robustness and does not evaluate LMMMO or any other attack.
- Risk is the percentage of accepted images classified incorrectly;
  model views count images given to the model per sample, including
  crops. The matched comparison keeps manifest order within score ties.

## Offline checks

All checks run offline with the Python standard library only (the unit
tests use a fake scorer and temporary fixtures; no model weights or
images are downloaded, and no GPU or external API is needed):

```sh
python -B check_reported_metrics.py
python -B check_pilot_results.py
python -B -m unittest discover
```

`check_pilot_results.py` validates the recorded pilot JSON against the
committed manifest: calibration/test counts, duplicate paths, label
range, split independence, and the formulas
`coverage = accepted / test_samples`,
`selective_risk = errors_among_accepted / accepted`, and
`mean_views = 1 + 2 * review_rate` (review adds two crops). It checks
internal consistency only; it does not re-run the pilot.

The same commands run in CI (`.github/workflows/verify.yml`).
