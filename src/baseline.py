import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_parquet("data/processed/complaints.parquet")
df = df[df["month"] != "2026-08"]

train = df[df["month"].isin(["2026-03", "2026-04", "2026-05"])]
valid = df[df["month"] == "2026-06"]

vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, stop_words="english")
X_train = vec.fit_transform(train["text"])
X_valid = vec.transform(valid["text"])

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, train["product"])
pred = model.predict(X_valid)

base = (valid["product"] == train["product"].mode()[0]).mean()
print("majority-class accuracy:", round(base, 3))
print("accuracy:", round(accuracy_score(valid["product"], pred), 3))
print("macro F1:", round(f1_score(valid["product"], pred, average="macro"), 3))

from sklearn.metrics import classification_report
print(classification_report(valid["product"], pred, digits=3))