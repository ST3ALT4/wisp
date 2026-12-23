from shop.pricing import net_price


def invoice(lines, rate):
    return [(name, net_price(gross, rate)) for name, gross in lines]
