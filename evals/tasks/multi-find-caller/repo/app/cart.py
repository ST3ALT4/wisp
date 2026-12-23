class Cart:
    """Prices are kept in cents."""

    def __init__(self):
        self.lines = []

    def add(self, price_cents, quantity=1):
        self.lines.append((price_cents, quantity))

    def subtotal_cents(self):
        return sum(price * quantity for price, quantity in self.lines)
