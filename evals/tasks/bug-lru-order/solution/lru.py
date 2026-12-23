class LRU:
    """Keeps the `size` most recently used entries."""

    def __init__(self, size):
        self.size = size
        self.data = {}

    def get(self, key, default=None):
        if key not in self.data:
            return default
        self.data[key] = self.data.pop(key)
        return self.data[key]

    def put(self, key, value):
        self.data.pop(key, None)
        self.data[key] = value
        if len(self.data) > self.size:
            oldest = next(iter(self.data))
            del self.data[oldest]
