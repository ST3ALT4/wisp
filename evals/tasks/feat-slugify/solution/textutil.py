import re


def truncate(text, width):
    """Cut `text` to `width` characters, ending in "..." when cut."""
    if len(text) <= width:
        return text
    return text[: max(0, width - 3)] + "..."


def slugify(text):
    """Turn `text` into a lower-case, dash-separated slug."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
