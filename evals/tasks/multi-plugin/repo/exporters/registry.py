_EXPORTERS = {}


def register(name):
    def wrap(fn):
        _EXPORTERS[name] = fn
        return fn

    return wrap


def export(name, data):
    if name not in _EXPORTERS:
        raise ValueError(f"unknown format {name!r}, use one of {sorted(_EXPORTERS)}")
    return _EXPORTERS[name](data)
