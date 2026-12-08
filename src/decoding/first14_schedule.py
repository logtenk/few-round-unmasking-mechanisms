"""Fixed first content quota; balance every remaining commitment slot."""
def quotas(canvas,rounds,first=14):
    assert rounds>=2 and 0<first<canvas
    base,extra=divmod(canvas-first,rounds-1)
    return [first]+[base+(i<extra) for i in range(rounds-1)]
