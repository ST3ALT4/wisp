from exporters.registry import register


@register("yaml")
def to_yaml(data):
    return "\n".join(f"{key}: {value}" for key, value in data.items())
