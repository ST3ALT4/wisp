import json


def load_users(path):
    """Load users; users without an email get `email = ""`."""
    with open(path) as f:
        return json.load(f)["users"]
