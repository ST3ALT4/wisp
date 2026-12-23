def area_row(name, area):
    label = name.strip().title()
    number = f"{area:,.2f}".rjust(12)
    return f"{label:<10}|{number} m2"


def perimeter_row(name, perimeter):
    label = name.strip().title()
    number = f"{perimeter:,.2f}".rjust(12)
    return f"{label:<10}|{number} m"


def volume_row(name, volume):
    label = name.strip().title()
    number = f"{volume:,.2f}".rjust(12)
    return f"{label:<10}|{number} m3"
