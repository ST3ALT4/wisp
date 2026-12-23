def format_row(name, value, unit):
    label = name.strip().title()
    number = f"{value:,.2f}".rjust(12)
    return f"{label:<10}|{number} {unit}"
