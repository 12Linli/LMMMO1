# LMMMO

[![Verify Python checks](https://github.com/12Linli/LMMMO1/actions/workflows/verify.yml/badge.svg)](https://github.com/12Linli/LMMMO1/actions/workflows/verify.yml)

This repository accompanies the ICCNC 2025 paper *An Adversarial Attack Method Based on Local Masking and Multi-stage Momentum Optimization*. [Paper and DOI](https://doi.org/10.1007/978-981-95-0129-8_24)

It contains two separate things that should not be conflated:

1. **Paper-reported results** — values transcribed from the paper's ImageNet tables (six classifiers), with an offline checker for the transcribed means.
2. **A ResNet-50 selective-classification pilot** — a later, small experiment on clean (non-adversarial) images. It is not part of the paper and does not evaluate the LMMMO attack.

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for protocols, caveats, and how to run each part, and [`CONTRIBUTING.md`](CONTRIBUTING.md) before proposing changes.

## Paper-reported ImageNet results (transcription check)

[`results/imagenet_lmmmo.csv`](results/imagenet_lmmmo.csv) records the six ImageNet classifier rows for LMMMO from Tables 2 and 3. ASR is a fraction. L2 and LPIPS use the paper's scales. The manuscript describes a random sample of 100 ImageNet validation classes with 10 images per class and reports resizing to 299 × 299. The original sample IDs, seed, and exact checkpoint revisions remain unverified.

```sh
python check_reported_metrics.py
```

The checker recomputes the unweighted means from the reported rows using only the Python standard library. It verifies the transcription only — it does not re-run the attack or the paper's experiments.

| Metric | Reported mean |
| --- | ---: |
| ASR | 0.989 |
| L2 | 0.234 |
| LPIPS | 0.342 |

## ResNet-50 selective classification pilot (separate from the paper)

This pilot is separate from the paper-reported results above: one ResNet-50, clean images, no adversarial examples. It starts with the pretrained ResNet-50 prediction on one image view. It compares acceptance based on the original confidence, review of every image, and review of images below a calibration threshold. Review adds two fixed diagonal crops, each covering 80% of the image width and height. The review score is the smaller of the original confidence and the mean probability the two crops assign to the original class. All three policies retain the same candidate class.

The [pilot manifest](results/resnet50_imagenet_pilot_manifest.csv) records 256 classes sampled with seed `20261207` from the ILSVRC2012 validation set. Each class contributes one calibration image and a different test image. Labels were checked against the ILSVRC2012 devkit. We used the public TorchVision `ResNet50_Weights.IMAGENET1K_V1` checkpoint and its standard preprocessing. The pilot uses its own sample, checkpoint and preprocessing protocol. [TorchVision ResNet-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)

Calibration sets a target coverage of 95% and a target staged review rate of 30%. The following test results use the frozen thresholds. The last column is a separate comparison that ranks test scores and accepts exactly 244 of 256 samples under each policy. It measures ranking quality at matched coverage. The calibrated cutoffs include exact ties. The matched comparison keeps manifest order within score ties. Risk is the percentage of accepted images classified incorrectly. Model views count images given to the model per sample, including crops.

| Policy | Test coverage | Test risk | Extra review | Mean model views | Risk at matched coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Confidence only | 98.05% | 19.12% | 0% | 1.00 | 44/244 (18.03%) |
| Review every image | 98.44% | 18.65% | 100% | 3.00 | 44/244 (18.03%) |
| Staged review | 98.44% | 18.65% | 22.27% | 1.45 | 43/244 (17.62%) |

Read the table with two caveats. First, test coverage overshot the calibration target: 98.05–98.44% actual versus 95% targeted, so the calibrated-coverage risk is not measured at 95% coverage. Second, the matched-coverage difference is one image — staged review 43/244 errors versus 44/244 for both other policies — which is not significant at this pilot size and is not evidence that staged review is better. [Full pilot output](results/resnet50_imagenet_pilot.json)

Two different acceptance counts appear above and should not be mixed up. At the frozen calibration thresholds, the policies accept 251, 252, and 252 of the 256 test images. The matched-coverage column instead ranks each policy's test scores and accepts exactly 244 under each, with 44, 44, and 43 errors — a one-image difference that does not support a claim that any policy is better. The aggregate JSON records only these totals; it cannot reconstruct per-image paired outcomes, so no paired test or interval is reported.

The recorded pilot output can be checked against the manifest offline, with the Python standard library only (no GPU, images, weights, or downloads):

```sh
python check_pilot_results.py
```

It verifies the calibration/test counts, duplicate paths, label range, split independence, and the coverage, selective-risk, and mean-views formulas. It does not re-run the model.

Install a compatible pair of PyTorch and TorchVision builds (unpinned in [`requirements.txt`](requirements.txt); the recorded run used torch `2.6.0+cu124` / torchvision `0.21.0+cu124`). Provide an ImageNet root containing `val/<WNID>/` with the original validation image filenames. CUDA is optional.

```sh
python evaluate_resnet50.py results/resnet50_imagenet_pilot_manifest.csv --image-root path/to/ILSVRC2012
```

For a custom CSV, use `path,class_index,split`, with zero-based TorchVision category indices and a split of `calibration` or `test`. Image paths can be absolute or relative to `--image-root`, which defaults to the manifest directory. See `--help` for the coverage, review rate and device options. [PyTorch installation](https://pytorch.org/get-started/locally/)

## Citation

OYOLO, Yu Lin, Yunyu Kang, Shuwu Chen, and Xiaolong Liu (2026). *An Adversarial Attack Method Based on Local Masking and Multi-stage Momentum Optimization*. In *Cloud and Network Computing* (ICCNC 2025), CCIS 2539, pp. 329–341. Springer. [DOI](https://doi.org/10.1007/978-981-95-0129-8_24)

Machine-readable citation metadata is available in [`CITATION.cff`](CITATION.cff).

## License

The code in this repository is available under the [MIT License](LICENSE), copyright OYOLO. That license covers the code only: it does not license the conference paper, any images (including the ImageNet images referenced by the pilot manifest), or any model weights, which remain under their respective owners' terms.
