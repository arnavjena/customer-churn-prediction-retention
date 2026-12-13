"""Read UCI Online Retail II and turn invoice lines into customer histories."""

from pathlib import Path
import hashlib, urllib.request, zipfile
import pandas as pd
import numpy as np

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
SHA = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
DAY = pd.Timedelta(days=1)


def load():
    path = Path("data/retail.zip")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError(
                "Source file changed. Review the download before using it."
            )
    with zipfile.ZipFile(path) as z, z.open("online_retail_II.xlsx") as book:
        return pd.concat(
            pd.read_excel(book, sheet_name=None, engine="calamine").values(),
            ignore_index=True,
        )


def clean(raw):
    audit = {
        "source_lines": len(raw),
        "missing_customer_before_cleanup": int(raw["Customer ID"].isna().sum()),
        "exact_repeats": int(raw.duplicated().sum()),
    }
    d = raw.drop_duplicates().dropna(subset=["Customer ID"]).copy()
    audit["identified_unique_lines"] = len(d)
    d["id"] = d["Customer ID"].astype(int)
    d["amount"] = d.Price * d.Quantity
    cancelled = d.Invoice.astype(str).str.upper().str.startswith("C") | (d.Quantity < 0)
    # Exclude adjustments such as postage and bank charges.
    item = d.StockCode.astype(str).str.match(r"^\d{5}")
    sales = d[~cancelled & item & (d.amount > 0)].copy()
    refunds = d[cancelled & item & (d.amount < 0)].copy()
    audit.update(
        sales_lines=len(sales),
        return_lines=len(refunds),
        other_excluded=len(d) - len(sales) - len(refunds),
    )
    return sales, refunds, audit


def snapshot(sales, refunds, when, label=True):
    t = pd.Timestamp(when)

    def before(x):
        return x[(x.InvoiceDate < t) & (x.InvoiceDate >= t - 180 * DAY)]

    past = before(sales)
    orders = (
        past.groupby(["id", "Invoice"])
        .agg(date=("InvoiceDate", "min"), value=("amount", "sum"))
        .reset_index()
    )
    g = orders.groupby("id")
    x = g.value.agg(orders="size", basket="median", spend="sum")
    x["days_since"] = (t - g.date.max()).dt.total_seconds() / 86400
    x["span"] = (g.date.max() - g.date.min()).dt.total_seconds() / 86400
    x = x[(x.orders >= 2) & (x.days_since <= 60)].copy()
    x["gap_ratio"] = x.days_since / (x["span"] / (x.orders - 1)).clip(lower=7)
    recent = orders[orders.date >= t - 60 * DAY].groupby("id")
    x["recent_orders"] = recent.size()
    x["change"] = x.recent_orders - (x.orders - x.recent_orders) / 2
    x["products"] = past.groupby("id").StockCode.nunique()
    x["returned_share"] = (
        -before(refunds).groupby("id").amount.sum().reindex(x.index, fill_value=0)
        / x.spend
    ).clip(0, 1)
    x["net_basket"] = x.basket.clip(upper=300) * (1 - x.returned_share)
    if label:
        if sales.InvoiceDate.max() < t + 90 * DAY:
            raise ValueError("Incomplete follow-up period")
        future = sales[(sales.InvoiceDate >= t) & (sales.InvoiceDate < t + 90 * DAY)]
        x["left"] = (~x.index.isin(future.id)).astype(int)
    return x
