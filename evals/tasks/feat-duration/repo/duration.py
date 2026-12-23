def parse_duration(text):
    """Parse a duration such as "1h30m", "45s" or "2d" and return whole seconds.

    Units are d, h, m and s. They must appear in that order, each at most once, and each
    needs a whole number in front. Anything else, including an empty string or spaces,
    raises ValueError.
    """
    raise NotImplementedError
