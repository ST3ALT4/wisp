def retry(fn, attempts=3, errors=(Exception,)):
    """Call `fn` up to `attempts` times until it does not raise."""
    count = 0
    while count <= attempts:
        try:
            return fn()
        except errors:
            count += 1
    return None
