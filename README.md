# LMMMO

This repository accompanies the ICCNC 2025 paper *An Adversarial Attack Method Based on Local Masking and Multi-stage Momentum Optimization*. The paper evaluates image-classifier robustness on standard vision benchmarks and reports results for Local Masking and Multi-stage Momentum Optimization (LMMMO). [Paper and DOI](https://doi.org/10.1007/978-981-95-0129-8_24)

## Check the reported ImageNet results

[`results/imagenet_lmmmo.csv`](results/imagenet_lmmmo.csv) records the LMMMO values for the six ImageNet classifiers listed in Tables 2 and 3 of the conference manuscript. ASR is recorded as a fraction. L2 and LPIPS use the paper's reported scales.

Run the checker with Python 3 from the repository root. It uses only the standard library.

```sh
python check_reported_metrics.py
```

The checker recomputes the unweighted mean across the six reported rows and compares each value with the corresponding table average. The check runs entirely on the reported numbers.

| Metric | Reported mean |
| --- | ---: |
| ASR | 0.989 |
| L2 | 0.234 |
| LPIPS | 0.342 |

## Citation

Liqiang Lin, Yu Lin, Yunyu Kang, Shuwu Chen, and Xiaolong Liu (2026). *An Adversarial Attack Method Based on Local Masking and Multi-stage Momentum Optimization*. In *Cloud and Network Computing* (ICCNC 2025), CCIS 2539, pp. 329–341. Springer. [DOI](https://doi.org/10.1007/978-981-95-0129-8_24)

Machine-readable citation metadata is available in [`CITATION.cff`](CITATION.cff).
