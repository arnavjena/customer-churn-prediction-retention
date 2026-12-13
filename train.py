"""Run from this directory. Every outcome window closes before the next split."""

import os

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "2"
from pathlib import Path
import json, joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from customers import load, clean, snapshot
from policy import plan, compare

R = Path("reports")
F = [
    "orders",
    "basket",
    "spend",
    "days_since",
    "span",
    "gap_ratio",
    "recent_orders",
    "change",
    "products",
    "returned_share",
]


def inputs(x):
    a = x[F].copy()
    for k in ["orders", "basket", "spend", "products", "gap_ratio"]:
        a[k] = np.log1p(a[k])
    return a


def log_odds(model, x):
    p = model.predict_proba(inputs(x))[:, 1].clip(0.00001, 0.99999)
    return np.log(p / (1 - p)).reshape(-1, 1)


def predict(pair, x):
    return pair[1].predict_proba(log_odds(pair[0], x))[:, 1]


def metrics(y, p):
    return dict(
        average_precision=average_precision_score(y, p),
        brier=brier_score_loss(y, p),
        roc_auc=roc_auc_score(y, p),
    )


def score(pair, x):
    x = x.copy()
    x["risk"] = predict(pair, x).round(8)
    x["net_basket"] = x.net_basket.round(2)
    return x


def export(x):
    a = x[
        ["risk", "net_basket", "orders", "days_since", "change", "returned_share"]
    ].copy()
    a["days_since"] = a.days_since.round(6)
    a["case"] = [f"R{i:04}" for i in range(1, len(a) + 1)]
    return a


def run(raw):
    R.mkdir(exist_ok=True)
    sales, refunds, audit = clean(raw)
    dates = pd.date_range("2010-06-01", periods=7, freq="QS-JUN")
    frames = [snapshot(sales, refunds, t, i < 6) for i, t in enumerate(dates)]
    print(audit)
    (R / "cleanup.json").write_text(json.dumps(audit, indent=2))
    pd.DataFrame(
        [
            dict(
                date=t.date(),
                customers=len(x),
                lapsed=x.left.sum() if "left" in x else None,
                rate=x.left.mean() if "left" in x else None,
            )
            for t, x in zip(dates, frames)
        ]
    ).to_csv(R / "windows.csv", index=False)
    train = pd.concat(frames[:3])
    cal, val, test, latest = frames[3:]
    models = {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Weighted logistic": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "Balanced forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=18,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=2,
        ),
        "Boosted trees": HistGradientBoostingClassifier(
            max_iter=70,
            max_leaf_nodes=7,
            l2_regularization=5,
            learning_rate=0.055,
            random_state=42,
        ),
    }
    candidates = {}
    rows = []
    for name, m in models.items():
        m.fit(inputs(train), train.left)
        calibrator = LogisticRegression(C=10).fit(log_odds(m, cal), cal.left)
        candidates[name] = (m, calibrator)
        v = score(candidates[name], val)
        rows.append(
            dict(
                model=name,
                **metrics(v.left, v.risk),
                simulated_net=compare(v).iloc[0].net,
            )
        )
    table = pd.DataFrame(rows).sort_values("brier")
    print(table.to_string(index=False))
    table.to_csv(R / "validation.csv", index=False)
    winner = table.iloc[0].model
    pair = candidates[winner]
    joblib.dump(pair, "model.joblib", compress=3)
    test = score(pair, test)
    latest = score(pair, latest)
    stats = dict(
        model=winner,
        **metrics(test.left, test.risk),
        base=test.left.mean(),
        mean_risk=test.risk.mean(),
        unique_train=train.index.nunique(),
    )
    print(stats)
    (R / "test.json").write_text(json.dumps(stats, indent=2))
    policies = compare(test)
    print(policies.to_string(index=False))
    policies.to_csv(R / "strategies.csv", index=False)
    pd.concat(
        [compare(test, n).iloc[:1].assign(limit=n) for n in [50, 100, 150, 250, 500]]
    ).to_csv(R / "capacity.csv", index=False)
    pd.concat(
        [
            compare(test, save=s).iloc[:1].assign(save=s)
            for s in [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
        ]
    ).to_csv(R / "sensitivity.csv", index=False)
    test.groupby(pd.qcut(test.risk, 5, duplicates="drop"), observed=True).agg(
        customers=("risk", "size"), predicted=("risk", "mean"), actual=("left", "mean")
    ).to_csv(R / "risk_groups.csv")
    rng = np.random.default_rng(42)
    importance = []
    for k in F:
        drops = [
            stats["average_precision"]
            - average_precision_score(
                test.left, predict(pair, test.assign(**{k: rng.permutation(test[k])}))
            )
            for _ in range(5)
        ]
        importance.append(dict(feature=k, ap_drop=np.mean(drops)))
    pd.DataFrame(importance).sort_values("ap_drop", ascending=False).to_csv(
        R / "importance.csv", index=False
    )
    export(test).assign(left=test.left).to_csv(R / "september.csv", index=False)
    cases = export(latest)
    cases.to_csv(R / "december.csv", index=False)
    queue = plan(cases)
    print(
        "DEC",
        len(queue),
        queue.expected.sum(),
        queue.risk.sum(),
        queue.expected.sum() / (3.5 * len(queue)),
    )
    queue.to_csv(R / "shortlist.csv", index=False)


if __name__ == "__main__":
    run(load())
