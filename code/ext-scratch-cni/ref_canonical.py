import datetime, math
def canonical(obj):
    import datetime as _dt
    def norm(o):
        if isinstance(o, dict): return {k: norm(o[k]) for k in sorted(o.keys())}
        if isinstance(o, (list, tuple)): return [norm(x) for x in o]
        if isinstance(o, _dt.datetime):
            u = o if o.tzinfo else o.replace(tzinfo=_dt.timezone.utc)
            u = u.astimezone(_dt.timezone.utc).replace(microsecond=0)
            return u.strftime("%Y-%m-%dT%H:%M:%SZ")
        if isinstance(o, float):
            if not math.isfinite(o): raise ValueError("non-finite")
            return o
        if isinstance(o, bool): return o
        if isinstance(o, int): return o
        if isinstance(o, str): return o
        raise TypeError(type(o))
    import json
    return json.dumps(norm(obj), ensure_ascii=False, separators=(",", ":")).encode("utf-8")