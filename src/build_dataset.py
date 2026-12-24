import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed/complaints.parquet")

COLS = {
    "Date received": "date",
    "Product": "product",
    "Issue": "issue",
    "Consumer complaint narrative": "text",
    "Complaint ID": "id",
}

parts = []
for f in sorted(RAW.glob("CCDB_Export_*.zip")):
    d = pd.read_csv(f, usecols=list(COLS), low_memory=False)
    d = d.rename(columns=COLS)
    d = d.dropna(subset=["text"])
    parts.append(d)
    print(f.name, len(d))

df = pd.concat(parts, ignore_index=True)
df["date"] = pd.to_datetime(df["date"])
before = len(df)
df = df.sort_values("date", kind="stable").drop_duplicates(subset="text", keep="first").reset_index(drop=True)
print("exact duplicate texts removed:", before - len(df))
df["month"] = df["date"].dt.to_period("M").astype(str)

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(OUT, index=False)

print(df.shape)
print("duplicate ids:", df["id"].duplicated().sum())
print(df.groupby("month").size())