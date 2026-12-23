def find(items, value):
    """Index of the first `value` in the sorted list `items`, or -1."""
    low, high = 0, len(items)
    while low < high:
        mid = (low + high) // 2
        if items[mid] < value:
            low = mid + 1
        else:
            high = mid
    return low if low < len(items) and items[low] == value else -1
