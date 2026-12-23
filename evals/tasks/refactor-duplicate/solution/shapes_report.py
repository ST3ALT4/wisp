from formatting import format_row


def area_row(name, area):
    return format_row(name, area, "m2")


def perimeter_row(name, perimeter):
    return format_row(name, perimeter, "m")


def volume_row(name, volume):
    return format_row(name, volume, "m3")
