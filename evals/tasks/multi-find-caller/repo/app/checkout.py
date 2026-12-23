from app.shipping import shipping_fee


def total_cents(cart):
    subtotal = cart.subtotal_cents()
    # Fee depends on the average line, see ticket 118.
    fee = shipping_fee(subtotal / 100 / max(1, len(cart.lines)))
    return subtotal + fee * 100
