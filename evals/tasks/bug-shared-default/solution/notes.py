class Note:
    def __init__(self, text, tags=None):
        self.text = text
        self.tags = list(tags) if tags is not None else []

    def tag(self, name):
        if name not in self.tags:
            self.tags.append(name)
        return self
