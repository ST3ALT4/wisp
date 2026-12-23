import re

_PATTERN = re.compile(r"(?:([0-9]+)d)?(?:([0-9]+)h)?(?:([0-9]+)m)?(?:([0-9]+)s)?")


def parse_duration(text):
    """Parse a duration such as "1h30m", "45s" or "2d" and return whole seconds.

    Units are d, h, m and s. They must appear in that order, each at most once, and each
    needs a whole number in front. Anything else, including an empty string or spaces,
    raises ValueError.
    """
    match = _PATTERN.fullmatch(text)
    if not text or not match:
        raise ValueError(f"bad duration: {text!r}")
    return sum(int(n or 0) * unit for n, unit in zip(match.groups(), (86400, 3600, 60, 1)))
