# Dataset: Credit Card Fraud Detection (mlg-ulb)

> The CSV file itself is **not stored in this repository** (≈151 MB, above GitHub's 100 MB file limit).
> Re-create it with one of the options below.

## Source

| Item | Value |
|---|---|
| Name | Credit Card Fraud Detection |
| Publisher | Machine Learning Group, Université Libre de Bruxelles (ULB), with Worldline |
| Canonical page | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| Licence (as listed on Kaggle) | Database: Open Database License; Contents: Database Contents License |
| File | `creditcard.csv` — 150,828,752 bytes |

**Checked automatically** by `scripts/download_dataset.py` every time the file is verified:

- **284,807** transactions, of which **492** are fraud (0.1727 %).
- Columns `Time`, `V1`–`V28`, `Amount`, `Class`. Every value is a finite number, and `Class` is only 0 or 1.

**Consistent with the data** (shown in `notebooks/01_data_exploration.ipynb`, not by the script):

- `Time` runs from 0 to 172,792 seconds, about 48 hours, matching the "two days" in the description.
- `V1`–`V28` have mean 0 and are uncorrelated with each other on the full file, as PCA components would be.

**Stated by the publisher; cannot be checked from the file:**

- Transactions made by European cardholders in **September 2013**.
- `V1`–`V28` come from a PCA transformation of original features that were not released, for confidentiality reasons.
- `Time` is seconds elapsed since the **first transaction in the dataset**, not a clock time or date.
- `Amount` is the transaction amount. The currency is not stated.
- `Class` is the **actual historical label**: 1 = fraud, 0 = legitimate.

## How to get the file

**Option A — automatic (public copy):**

```powershell
python scripts/download_dataset.py --download
```

Downloads the copy hosted by the TensorFlow team for their imbalanced-classification tutorial
(`storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`). Its size equals the size
Kaggle reports. The script checks the MD5 checksum, then validates the content.

**Option B — manual from Kaggle:**

1. Sign in at the Kaggle page above and click **Download**.
2. Unzip the archive.
3. Put `creditcard.csv` in this `dataset/` folder.
4. Run `python scripts/download_dataset.py` to verify it.

## What verification checks

Header = `Time, V1..V28, Amount, Class` · every row has 31 finite numeric values (no text, blanks, `nan`
or `inf`) · `Class` ∈ {0, 1} · 284,807 rows · 492 frauds. The size and MD5 checksum are compared with the
published copy for information. Analysis should only start after the script prints `PASSED`.

## What this dataset CANNOT tell us

Being honest about these limits is part of the analysis:

- **No customer, card, merchant or location identifiers.** Customer-level or geographic insights
  cannot be derived from this data.
- **No calendar dates.** "Hour of day" can only be approximated from `Time` (seconds since the first
  transaction), and only two days are covered — so there is no real long-term "fraud trend".
- **Anonymised features.** `V1`–`V28` cannot be interpreted as business variables (e.g. "merchant type").
- **The publisher's PCA saw every row.** The means of `V1`–`V28` are exactly 0 only on the full file, so the PCA
  was computed on all 284,807 rows, including rows that later fall into this project's test sets. It used no
  labels and cannot be undone. Its effect should be small, but performance figures are not 100 % free of
  shared information.
- **2013, European cardholders, one data source** (collected with Worldline). Fraud patterns change over time;
  results may not transfer to today's transactions or other markets.

## Citation requested by the publishers

Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi.
*Calibrating Probability with Undersampling for Unbalanced Classification.*
In Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.

(The Kaggle page lists further related papers by the same group.)
