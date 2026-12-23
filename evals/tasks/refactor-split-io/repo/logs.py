def summarize(path):
    """Count log lines per level; lines look like "2024-01-01 ERROR message"."""
    counts = {}
    with open(path) as f:
        for line in f:
            parts = line.split(maxsplit=2)
            if len(parts) < 2:
                continue
            level = parts[1].upper()
            counts[level] = counts.get(level, 0) + 1
    return counts
