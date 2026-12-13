"""The same offer rules are used for all groups in a comparison."""

import numpy as np
import pandas as pd


def plan(x, limit=150, save=0.20, cost=3.5, margin=0.35):
    if not 0 <= save <= 1 or not 0 <= margin <= 1 or cost < 0 or limit < 0:
        raise ValueError("Check campaign settings")
    out = x.copy()
    out["profit_per_return"] = out.net_basket * margin
    out["expected"] = out.risk * save * out.profit_per_return - cost
    out = out.sort_values("expected", ascending=False, kind="stable")
    return out[out.expected > 0].head(limit)


def compare(x, limit=150, save=0.20, cost=3.5, margin=0.35):
    best = plan(x, limit, save, cost, margin)
    n = len(best)
    groups = {
        "Expected gain": best,
        "Highest risk": x.nlargest(n, "risk"),
        "Largest typical basket": x.nlargest(n, "net_basket"),
        "Longest since purchase": x.nlargest(n, "days_since"),
        "Everyone": x,
    }
    rows = []
    for name, g in groups.items():
        spent = len(g) * cost
        gain = (g.left * g.net_basket).sum() * margin * save - spent
        rows.append(
            dict(
                rule=name,
                contacted=len(g),
                lapsed=int(g.left.sum()),
                precision=g.left.mean() if len(g) else 0,
                recall=g.left.sum() / max(x.left.sum(), 1),
                cost=spent,
                net=gain,
                roi=gain / spent if spent else None,
                forecast=(g.risk * g.net_basket).sum() * margin * save - spent,
            )
        )
    return pd.DataFrame(rows)
