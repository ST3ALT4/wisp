import json

from todo.model import Item


class Store:
    def __init__(self, items=None):
        self.items = items or []

    def add(self, title, due=None):
        item = Item(title, due=due)
        self.items.append(item)
        return item

    def save(self, path):
        with open(path, "w") as f:
            json.dump([{"title": i.title, "done": i.done, "due": i.due} for i in self.items], f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls([Item(d["title"], d["done"], d.get("due")) for d in json.load(f)])
