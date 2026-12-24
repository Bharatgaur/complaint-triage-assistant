# Complaint Triage Assistant

Reads a consumer financial complaint and produces a **triage card**: the likely product category, a confidence score, a routing suggestion, a suggested issue, and the five most similar past complaints in that category. Every line of the card comes from a real past complaint, and no text is generated, so nothing can be made up.

![Triage card in the Streamlit demo](docs/demo.png)

## What it does

1. A TF-IDF and logistic regression classifier predicts the product category (11 classes).
2. If the confidence is 0.8 or higher, the card says to route the complaint automatically. Otherwise it says to send it to a person.
3. The five most similar past complaints are found by cosine similarity, searching only inside the predicted category. Each is shown with its complaint ID, issue, similarity and the start of its text.
4. The suggested issue is the most common issue among those five complaints. It is a suggestion only.

## Results

Data: public narratives from the CFPB Consumer Complaint Database, March to July 2026 (78,662 complaints after removing exact duplicate texts). Split by time, so the model is always tested on a later month than it was trained on.

| Stage | Data | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| Validation | Train March to May (54,260), test June (15,162) | 0.797 | 0.715 |
| Final test, used once | Train March to June (69,422), test July (9,239) | 0.807 (95% range 0.799 to 0.815) | 0.739 |

Guessing the biggest category every time would give 0.235 on July.

Routing on the July test:

| Group | Share of complaints | Accuracy |
| --- | --- | --- |
| Confidence 0.8 or higher (auto-route) | 43.8% | 0.939 |
| Below 0.8 (send to a person) | 56.2% | 0.704 |

Confidence is useful: on the June sample, accuracy rose from 54% in the lowest confidence band to 97% in the highest.

**Retrieval** (June validation, five neighbours; share of complaints where the closest match has the same category, and where at least one of the five does):

| Method | Closest match | At least one of five |
| --- | --- | --- |
| TF-IDF | 0.618 | 0.873 |
| Sentence embeddings (MiniLM, run on a Colab GPU) | 0.725 | 0.916 |

Embeddings find more relevant complaints, but the demo uses TF-IDF so it runs on a laptop with no deep-learning libraries.

## What I found, including the weak spots

- **Exact duplicate texts inflated my first results.** 8,381 complaints had a text identical to another one, and 1,260 of the 16,820 June texts also appeared in training. I removed them and re-measured everything; accuracy fell from 0.813 to 0.797. Lightly edited copies can still remain.
- **Some categories are hard.** On validation, Debt or credit management (F1 0.36, 144 complaints), Prepaid card (0.44) and Credit reporting (0.56) are weak. Credit reporting is over-predicted (precision 0.42).
- **The suggested issue is weak.** It is exactly right for about 4 in 10 complaints (0.423 on July), so the card labels it as a suggestion.
- **Complaints can sit between categories.** One example was a debt-collection complaint about a mortgage, predicted as Mortgage with full confidence.

The full write-up is in [`docs/evaluation_report.md`](docs/evaluation_report.md).

## Data

The live CFPB database no longer carries complaint narratives (the newest records in its API have no narrative field). The narratives were archived as monthly ZIP exports, which are the data source here: <https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/>. The live database data is released under CC0; the archive page states no separate terms. The August 2026 export has only one narrative, so it is not used. The mix of categories among narratives differs from the full database (for example, credit reporting is rare here). CFPB removes personal information from narratives before publishing; masked values appear as XXXX.

The raw files are not stored in this repository.

## Run it yourself

1. Download the monthly exports for March to July 2026 from the archive page above and put the ZIP files in `data/raw/`.
2. Install: `pip install pandas scikit-learn pyarrow streamlit`
3. Build the dataset: `python src/build_dataset.py`
4. Baseline: `python src/baseline.py`
5. Retrieval: `python src/retrieve.py` (embedding version: `src/retrieve_embed.py`, for a GPU)
6. Evaluation on a June sample: `python src/eval_triage.py`
7. One-time test on July: `python src/final_test.py`
8. Demo: `streamlit run src/app.py` (the first start trains the model and takes a minute or two)

## Limits

Five months of one agency's data, with fewer narratives each month. This is a demo that runs locally, not a deployed service. It has not been checked for fairness across groups of complainants. The routing rule (0.8) was chosen on June and not tuned on July. A real team would need its own categories and a person reviewing the low-confidence cases.
