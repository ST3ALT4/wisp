from app.settings import FREE_SHIPPING_FROM, SHIPPING_FEE


def shipping_fee(subtotal):
    """Orders above the limit ship for free. `subtotal` is in whole currency units."""
    return 0 if subtotal > FREE_SHIPPING_FROM else SHIPPING_FEE
