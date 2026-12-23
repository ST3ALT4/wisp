from app.shipping import shipping_fee


def total_cents(cart):
    subtotal = cart.subtotal_cents()
    return subtotal + shipping_fee(subtotal / 100) * 100
