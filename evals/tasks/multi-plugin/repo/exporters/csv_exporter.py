from exporters.registry import register


@register("csv")
def to_csv(data):
    return "\n".join(f"{key},{value}" for key, value in data.items())
