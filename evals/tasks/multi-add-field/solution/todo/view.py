def render(item):
    mark = "x" if item.done else " "
    due = f" (due {item.due})" if item.due else ""
    return f"[{mark}] {item.title}{due}"
