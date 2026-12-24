import numpy as np
import pandas as pd

from triage import Triage

df = pd.read_parquet("data/processed/complaints.parquet")
df = df[df["month"] != "2026-08"]
train = df[df["month"].isin(["2026-03", "2026-04", "2026-05"])]
valid = df[df["month"] == "2026-06"].sample(3000, random_state=0)

t = Triage(train)

rows = []
for _, r in valid.iterrows():
    out = t.run(r["text"])
    rows.append({
        "product_ok": out["product"] == r["product"],
        "issue_ok": out["issue"] == r["issue"],
        "confidence": out["confidence"],
    })
res = pd.DataFrame(rows)

print("product accuracy:", round(res["product_ok"].mean(), 3))
print("issue accuracy:", round(res["issue_ok"].mean(), 3))
print("issue accuracy when product is right:", round(res.loc[res["product_ok"], "issue_ok"].mean(), 3))
print("average confidence:", round(res["confidence"].mean(), 3))

res["bin"] = pd.cut(res["confidence"], [0, 0.5, 0.8, 0.95, 1.0])
print(res.groupby("bin", observed=True)["product_ok"].agg(["mean", "count"]))