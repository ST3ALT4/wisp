import csv
import sys


def total(path):
    """Sum of the amount column."""
    with open(path, newline="") as f:
        return sum(float(row["amount"]) for row in csv.DictReader(f))


if __name__ == "__main__":
    print(f"{total(sys.argv[1]):.2f}")
