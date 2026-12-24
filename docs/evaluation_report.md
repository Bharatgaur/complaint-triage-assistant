# Evaluation report

**Task:** predict the product category of a consumer complaint from its text, and show similar past complaints.
**Data:** CFPB Consumer Complaint Database narratives, March to July 2026, from the archive exports.

## Data and split

| Item | Value |
| --- | --- |
| Narratives in the six exports (March to August 2026) | 87,043 |
| Exact duplicate texts removed (keep the earliest) | 8,381 |
| Rows after cleaning | 78,662 (August has 1 row and is not used) |
| Train (March to May) | 54,260 |
| Validation (June) | 15,162 |
| Test (July) | 9,239 |

The August 2026 export contains one narrative; narratives per month fell from about 21,600 in March to about 10,000 in July, so recent months are thinner. Among narratives the category mix drifted mildly: debt collection fell from 38% of complaints in March to 27% in July.

## Models

- **Classifier:** TF-IDF (50,000 features, one- and two-word phrases, English stop words, minimum 3 documents) with balanced logistic regression. Final model refit on March to June.
- **Retrieval:** cosine similarity on the same TF-IDF vectors, searched within the predicted category. An embedding version (all-MiniLM-L6-v2, texts cut at 256 tokens) was run on a Colab GPU as an experiment.
- **Confidence rule:** route automatically at 0.8 or higher, chosen from the June results.

## Validation (June)

| Measure | Result |
| --- | --- |
| Accuracy | 0.797 (majority-class guess: 0.254) |
| Macro F1 | 0.715 |
| Retrieval, TF-IDF: closest match / at least one of five / vote of five | 0.618 / 0.873 / 0.682 |
| Retrieval, embeddings: closest match / at least one of five / vote of five | 0.725 / 0.916 / 0.775 |

On a random sample of 3,000 June complaints, the full card gave: product accuracy 0.789, suggested-issue accuracy 0.405 (0.51 when the product was right).

| Confidence band | Complaints | Share correct |
| --- | --- | --- |
| 0 to 0.5 | 757 | 54% |
| 0.5 to 0.8 | 1,017 | 80% |
| 0.8 to 0.95 | 763 | 92% |
| 0.95 to 1.0 | 463 | 97% |

Weakest categories on June: Credit reporting (F1 0.56; precision 0.42, recall 0.85), Debt or credit management (0.36), Prepaid card (0.44), Payday and personal loans (0.65), Money transfer (0.69). Strongest: Mortgage (0.93), Student loan (0.91), Debt collection (0.86).

## Final test (July, used once)

| Measure | Result |
| --- | --- |
| Rows | 9,239 |
| Accuracy | 0.807 (95% range 0.799 to 0.815, 1,000 bootstrap resamples) |
| Macro F1 | 0.739 |
| Majority-class accuracy | 0.235 |
| Share routed automatically (confidence 0.8 or higher) | 43.8%, with 0.939 accuracy |
| Accuracy on the rest | 0.704 |
| Suggested issue, exact match (3,000-complaint sample) | 0.423 |

Nothing was changed after this result.

## A correction made during the work

The first runs included exact duplicate texts. After removing them, validation accuracy moved from 0.813 to 0.797 and macro F1 from 0.729 to 0.715. Retrieval figures were re-measured as well. The numbers above are the corrected ones.

## Limits

- Lightly edited copies of the same complaint can still sit in both training and test data.
- The issue suggestion is weak and should not be trusted without review.
- The 0.8 rule was set on June; its July result is a check, not a promise for other periods.
- Narratives come from an archive that ends in August 2026 and thins out each month; the mix differs from the full database.
- Complaints between two categories (for example mortgage debt in collection) are often confidently misrouted.
- No fairness analysis across groups of complainants has been done.
