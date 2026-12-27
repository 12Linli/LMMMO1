# Contributing

Thanks for your interest in this repository. It holds two separate things —
transcribed paper-reported results with an offline checker, and a small
ResNet-50 selective-classification pilot on clean images. See
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for what each part does and does
not show before proposing changes.

## Ground rules

- **Keep the two parts separate.** Paper-reported values (six classifiers)
  and pilot results (one ResNet-50, clean images) must never be merged,
  averaged together, or presented as if one validates the other.
- **Report results as measured.** Do not round a one-image difference into
  an improvement claim, and keep caveats (sample size, coverage versus
  target, clean vs. adversarial images) attached to any number you quote.
  If a result is not significant, say so.
- **No fabricated or unverifiable claims.** New numbers need the code,
  manifest, seed, checkpoint, and environment that produced them. If a
  detail is unknown or unverified, label it as such instead of filling it
  in.
- **Do not commit datasets or model weights.** ImageNet images and
  checkpoints stay out of the repository; reference them by manifest,
  filename, and public checkpoint name.
- The code is MIT-licensed (see `LICENSE`, copyright OYOLO). That
  license covers code only — not the paper, images, or model weights.
  Please do not change licensing terms in a pull request; raise it in an
  issue first.

## Running the checks

All checks are offline and use only the Python standard library:

```sh
python -B check_reported_metrics.py
python -B check_pilot_results.py
python -B -m unittest discover
```

Please make sure all pass before opening a pull request. The pilot itself
needs PyTorch/TorchVision/Pillow (see `requirements.txt`) and your own
ILSVRC2012 copy; it is not run in CI.

## Pull requests

- Keep changes focused: one fix or one documented addition per PR.
- If you change a recorded result, include the full command, environment
  (torch/torchvision versions, device), and the raw output JSON so the
  change can be checked.
- If you change thresholds, scoring, or the manifest format, add or update
  unit tests in `test_evaluate_resnet50.py` using the fake-scorer pattern
  already there, so tests stay offline.
- Documentation fixes are welcome, especially anything that makes the
  paper-vs-pilot distinction or the caveats clearer.
