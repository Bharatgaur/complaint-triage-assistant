# Run on Google Colab with a GPU (T4). Upload data/processed/complaints.parquet first.
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

df = pd.read_parquet("complaints.parquet")
df = df[df["month"] != "2026-08"].reset_index(drop=True)

model = SentenceTransformer("all-MiniLM-L6-v2", device="cuda")
model.max_seq_length = 256

t = time.time()
emb = model.encode(df["text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=True)
print(emb.shape, round(time.time() - t), "seconds")

train_idx = df.index[df["month"].isin(["2026-03", "2026-04", "2026-05"])]
valid_idx = df.index[df["month"] == "2026-06"]

E_train = torch.tensor(emb[train_idx], device="cuda")
E_valid = torch.tensor(emb[valid_idx], device="cuda")
train_products = df.loc[train_idx, "product"].to_numpy()
valid_products = df.loc[valid_idx, "product"].to_numpy()

K = 5
top1 = hit = vote = 0
for start in range(0, len(valid_idx), 1000):
    sims = E_valid[start:start + 1000] @ E_train.T
    top = sims.topk(K, dim=1).indices.cpu().numpy()
    for row, idx in enumerate(top):
        true = valid_products[start + row]
        found = train_products[idx]
        top1 += found[0] == true
        hit += true in found
        vote += Counter(found).most_common(1)[0][0] == true

n = len(valid_idx)
print("top-1 same product:", round(top1 / n, 3))
print("hit@5:", round(hit / n, 3))
print("vote accuracy:", round(vote / n, 3))