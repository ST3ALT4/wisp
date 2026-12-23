from shop import pricing


def row(name, gross, rate):
    return f"{name};{pricing.net_price(gross, rate):.2f}"


# Not the function: this label is part of the file format.
HEADER = "name;calculated"
