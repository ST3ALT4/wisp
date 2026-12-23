import sys


def total(path):
    """Sum of the amount column."""
    result = 0.0
    with open(path) as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            try:
                result += float(parts[2])
            except (IndexError, ValueError):
                pass
    return result


if __name__ == "__main__":
    print(f"{total(sys.argv[1]):.2f}")
