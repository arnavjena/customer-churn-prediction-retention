"""Embed the two anonymized tables so the dashboard runs offline."""

from pathlib import Path
import pandas as pd


def build():
    html = Path("layout.txt").read_text(encoding="utf-8")
    for month in ("september", "december"):
        data = pd.read_csv(f"reports/{month}.csv")
        html = html.replace(f"__{month}__", data.to_json(orient="values"))
    Path("index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()
