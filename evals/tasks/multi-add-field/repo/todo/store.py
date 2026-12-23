import json

from todo.model import Item


class Store:
    def __init__(self, items=None):
        self.items = items or []

    def add(self, title):
        item = Item(title)
        self.items.append(item)
        return item

    def save(self, path):
        with open(path, "w") as f:
            json.dump([{"title": i.title, "done": i.done} for i in self.items], f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls([Item(d["title"], d["done"]) for d in json.load(f)])
