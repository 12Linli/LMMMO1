## What this changes

<!-- One or two sentences. Link the issue if there is one. State whether it
     touches the paper-reported transcription/checker, the ResNet-50 pilot,
     or only documentation. -->

## Verification

- [ ] `python -B check_reported_metrics.py` passes
- [ ] `python -B -m unittest discover` passes
- [ ] Paper-reported values and pilot results remain separate; neither is
      presented as validating the other
- [ ] New numbers include code, manifest, seed, checkpoint, and environment;
      unverified details are labelled unverified, not filled in
- [ ] Caveats (sample size, coverage vs. target, clean vs. adversarial
      images, significance) stay attached to any quoted number
- [ ] No dataset images or model weights committed
- [ ] No licensing terms added or changed (raise licensing in an issue first)
