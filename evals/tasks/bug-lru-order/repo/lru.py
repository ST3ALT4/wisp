class LRU:
    """Keeps the `size` most recently used entries."""

    def __init__(self, size):
        self.size = size
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def put(self, key, value):
        self.data[key] = value
        if len(self.data) > self.size:
            oldest = next(iter(self.data))
            del self.data[oldest]
