"""Check the LMMMO averages reported in the ICCNC ImageNet results."""

import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean


RESULTS = Path(__file__).resolve().parent / "results" / "imagenet_lmmmo.csv"
REPORTED_MEANS = {
    "asr": Decimal("0.989"),
    "l2": Decimal("0.234"),
    "lpips": Decimal("0.342"),
}
TABLE_PRECISION = Decimal("0.001")


def main():
    with RESULTS.open(encoding="utf-8", newline="") as results:
        rows = list(csv.DictReader(results))

    if len(rows) != 6 or len({row["model"] for row in rows}) != 6:
        raise SystemExit("Expected six distinct classifiers in the ImageNet table.")

    for metric, reported in REPORTED_MEANS.items():
        average = mean(Decimal(row[metric]) for row in rows)
        rounded = average.quantize(TABLE_PRECISION, rounding=ROUND_HALF_UP)
        if rounded != reported:
            raise SystemExit(f"{metric.upper()}: computed {rounded}, paper reports {reported}.")
        print(f"{metric.upper()}: {rounded}")


if __name__ == "__main__":
    main()
