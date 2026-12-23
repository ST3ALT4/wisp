_PAIRS = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
    (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
]


def to_roman(n):
    if not 1 <= n <= 3999:
        raise ValueError(n)
    out = ""
    for value, digits in _PAIRS:
        while n >= value:
            out += digits
            n -= value
    return out


def from_roman(s):
    total, rest = 0, s
    for value, digits in _PAIRS:
        while rest.startswith(digits):
            total += value
            rest = rest[len(digits):]
    if rest or not 1 <= total <= 3999 or to_roman(total) != s:
        raise ValueError(s)
    return total
