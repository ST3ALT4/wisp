def net_price(gross, rate):
    """Price without tax."""
    return round(gross / (1 + rate), 2)
