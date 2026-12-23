def find(items, value):
    """Index of the first `value` in the sorted list `items`, or -1."""
    low, high = 0, len(items) - 1
    while low < high:
        mid = (low + high) // 2
        if items[mid] == value:
            return mid
        if items[mid] < value:
            low = mid
        else:
            high = mid
    return -1
