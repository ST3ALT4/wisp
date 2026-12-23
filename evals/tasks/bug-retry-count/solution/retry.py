def retry(fn, attempts=3, errors=(Exception,)):
    """Call `fn` up to `attempts` times until it does not raise."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except errors:
            if attempt == attempts:
                raise
