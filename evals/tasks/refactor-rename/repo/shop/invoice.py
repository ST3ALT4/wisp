from shop.pricing import calc


def invoice(lines, rate):
    return [(name, calc(gross, rate)) for name, gross in lines]
