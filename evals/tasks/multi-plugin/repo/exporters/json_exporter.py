import json

from exporters.registry import register


@register("json")
def to_json(data):
    return json.dumps(data)
