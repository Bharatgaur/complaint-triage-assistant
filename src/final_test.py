import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from triage import Triage

df = pd.read_parquet("data/processed/complaints.parquet")
df = df[df["month"] != "2026-08"]
train = df[df["month"].isin(["2026-03", "2026-04", "2026-05", "2026-06"])]
test = df[df["month"] == "2026-07"]

t = Triage(train)
X = t.vec.transform(test["text"])
probs = t.clf.predict_proba(X)
pred = t.clf.classes_[probs.argmax(axis=1)]
conf = probs.max(axis=1)
y = test["product"].to_numpy()
ok = pred == y

print("test rows:", len(test))
print("majority-class accuracy:", round((y == train["product"].mode()[0]).mean(), 3))
print("accuracy:", round(ok.mean(), 3))
print("macro F1:", round(f1_score(y, pred, average="macro"), 3))

rng = np.random.default_rng(0)
accs = [ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(1000)]
low, high = np.percentile(accs, [2.5, 97.5])
print("accuracy 95% range:", round(low, 3), "to", round(high, 3))

auto = conf >= 0.8
print("auto-routed share:", round(auto.mean(), 3))
print("accuracy on auto-routed:", round(ok[auto].mean(), 3))
print("accuracy on the rest:", round(ok[~auto].mean(), 3))

sample = test.sample(3000, random_state=0)
issue_ok = [t.run(r["text"])["issue"] == r["issue"] for _, r in sample.iterrows()]
print("issue accuracy (3000 sample):", round(np.mean(issue_ok), 3))