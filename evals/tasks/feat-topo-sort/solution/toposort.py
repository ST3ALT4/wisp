import heapq


def toposort(deps):
    names = set(deps) | {d for ds in deps.values() for d in ds}
    waiting = {n: set(deps.get(n, ())) for n in names}
    ready = [n for n in names if not waiting[n]]
    heapq.heapify(ready)
    out = []
    while ready:
        name = heapq.heappop(ready)
        out.append(name)
        for other in names:
            if name in waiting[other]:
                waiting[other].remove(name)
                if not waiting[other]:
                    heapq.heappush(ready, other)
    if len(out) != len(names):
        raise ValueError("dependency cycle")
    return out
