def count_levels(lines):
    """Count log lines per level; lines look like "2024-01-01 ERROR message"."""
    counts = {}
    for line in lines:
        parts = line.split(maxsplit=2)
        if len(parts) < 2:
            continue
        level = parts[1].upper()
        counts[level] = counts.get(level, 0) + 1
    return counts


def summarize(path):
    """Count the levels in a log file."""
    with open(path) as f:
        return count_levels(f)
