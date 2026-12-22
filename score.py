"""Score another invoice export with the UCI column names."""

import argparse
import joblib
import pandas as pd

from customers import DAY, clean, snapshot
from policy import plan
from train import score


def shortlist(path, date, limit):
    sales, refunds, _ = clean(
        pd.read_csv(path, parse_dates=["InvoiceDate"], low_memory=False)
    )
    t = pd.Timestamp(date)
    if pd.isna(t) or sales.InvoiceDate.isna().any() or refunds.InvoiceDate.isna().any():
        raise ValueError("Provide valid invoice dates and a forecast date.")
    # Later transactions cannot establish that the input was current at scoring time.
    history = sales.loc[sales.InvoiceDate < t]
    if (
        history.empty
        or history.InvoiceDate.min() > t - 180 * DAY
        or history.InvoiceDate.max() < t - 7 * DAY
    ):
        raise ValueError(
            "Supply at least 180 days of transactions through the week before the cutoff."
        )
    x = snapshot(history, refunds, t, label=False)
    if x.empty:
        raise ValueError("No eligible shoppers")
    return plan(score(joblib.load("model.joblib"), x), limit=limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("date", help="First day of the forecast, YYYY-MM-DD")
    parser.add_argument("--limit", type=int, default=150)
    args = parser.parse_args()
    result = shortlist(args.csv, args.date, args.limit)
    result.to_csv("private_shortlist.csv")
    print(f"Saved {len(result)} rows to private_shortlist.csv. Keep it private.")
