def merge(intervals):
    raise NotImplementedError


def total_length(intervals):
    """Length covered by the intervals, counting overlaps once."""
    return sum(end - start for start, end in merge(intervals))
