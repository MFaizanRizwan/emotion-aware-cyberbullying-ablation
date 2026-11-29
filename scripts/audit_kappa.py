"""External error audit: Cohen's kappa and bucket shares from the two authors' labels.

Fill `annotator_A_bucket` and `annotator_B_bucket` (codes a-e) in results/error_audit_sheet.csv
(downloaded from the Kaggle run), independently, then run:

    python scripts/audit_kappa.py path/to/error_audit_sheet.csv
"""
import sys
import pandas as pd
from sklearn.metrics import cohen_kappa_score

BUCKETS = {"a": "sarcasm or joke", "b": "missing context", "c": "non-abusive profanity",
           "d": "label-space mismatch", "e": "platform noise"}

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "results/error_audit_sheet.csv")
A = df["annotator_A_bucket"].astype(str).str.strip().str.lower()
B = df["annotator_B_bucket"].astype(str).str.strip().str.lower()
ok = A.isin(list(BUCKETS)) & B.isin(list(BUCKETS))
if not ok.all():
    print(f"{(~ok).sum()} rows are not labelled with a-e by both annotators; they are skipped.")
A, B, d = A[ok], B[ok], df[ok]
print(f"Posts labelled by both: {len(A)}")
print(f"Raw agreement: {(A == B).mean():.3f} | Cohen's kappa: {cohen_kappa_score(A, B):.3f}")
shares = pd.DataFrame({"annotator A": A.value_counts(normalize=True), "annotator B": B.value_counts(normalize=True)}).reindex(list(BUCKETS)).fillna(0)
shares.index = [f"{k} {v}" for k, v in BUCKETS.items()]
print("\nBucket shares:"); print(shares.round(3).to_string())
agreed = A[A == B]
print("\nAgreed bucket by true class (posts where both annotators agree):")
print(pd.crosstab(d.loc[agreed.index, "true_label"], agreed.map(BUCKETS)).to_string())
