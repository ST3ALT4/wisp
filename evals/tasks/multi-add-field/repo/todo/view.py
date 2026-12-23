def render(item):
    mark = "x" if item.done else " "
    return f"[{mark}] {item.title}"
