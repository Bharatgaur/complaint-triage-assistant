import numpy as np
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

K = 5


class Triage:
    def __init__(self, train):
        self.train = train.reset_index(drop=True)
        self.vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, stop_words="english", dtype=np.float32)
        self.X = self.vec.fit_transform(self.train["text"])
        self.clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        self.clf.fit(self.X, self.train["product"])
        self.products = self.train["product"].to_numpy()

    def run(self, text):
        x = self.vec.transform([text])
        probs = self.clf.predict_proba(x)[0]
        best = probs.argmax()
        sims = (x @ self.X.T).toarray()[0]
        sims[self.products != self.clf.classes_[best]] = -1
        top = np.argsort(-sims)[:K]
        similar = []
        for i in top:
            r = self.train.iloc[i]
            similar.append({
                "id": int(r["id"]),
                "product": r["product"],
                "issue": r["issue"],
                "similarity": round(float(sims[i]), 3),
                "snippet": r["text"][:300],
            })
        issue = Counter(s["issue"] for s in similar).most_common(1)[0][0]
        return {
            "product": self.clf.classes_[best],
            "confidence": float(probs[best]),
            "issue": issue,
            "similar": similar,
        }


if __name__ == "__main__":
    df = pd.read_parquet("data/processed/complaints.parquet")
    df = df[df["month"] != "2026-08"]
    train = df[df["month"].isin(["2026-03", "2026-04", "2026-05"])]
    valid = df[df["month"] == "2026-06"]

    t = Triage(train)
    row = valid.iloc[0]
    out = t.run(row["text"])
    print("TRUE:", row["product"], "|", row["issue"])
    print("PRED:", out["product"], round(out["confidence"], 3), "|", out["issue"])
    for s in out["similar"]:
        print(s["id"], s["similarity"], s["product"], "|", s["issue"])