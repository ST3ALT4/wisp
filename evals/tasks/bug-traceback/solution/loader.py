import json


def load_users(path):
    """Load users; users without an email get `email = ""`."""
    with open(path) as f:
        users = json.load(f)["users"]
    return [{**u, "email": u.get("email") or ""} for u in users]
