import numpy as np
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_parquet("data/processed/complaints.parquet")
df = df[df["month"] != "2026-08"]

train = df[df["month"].isin(["2026-03", "2026-04", "2026-05"])]
valid = df[df["month"] == "2026-06"]

vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, stop_words="english", dtype=np.float32)
X_train = vec.fit_transform(train["text"])
X_valid = vec.transform(valid["text"])

train_products = train["product"].to_numpy()
valid_products = valid["product"].to_numpy()

K = 5
top1 = hit = vote = 0
for start in range(0, len(valid), 500):
    sims = (X_valid[start:start + 500] @ X_train.T).toarray()
    top = np.argsort(-sims, axis=1)[:, :5]
    for row, idx in enumerate(top):
        true = valid_products[start + row]
        found = train_products[idx]
        top1 += found[0] == true
        hit += true in found
        vote += Counter(found).most_common(1)[0][0] == true

n = len(valid)
print("top-1 same product:", round(top1 / n, 3))
print("hit@5:", round(hit / n, 3))
print("vote accuracy:", round(vote / n, 3))