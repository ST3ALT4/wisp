def truncate(text, width):
    """Cut `text` to `width` characters, ending in "..." when cut."""
    if len(text) <= width:
        return text
    return text[: max(0, width - 3)] + "..."
