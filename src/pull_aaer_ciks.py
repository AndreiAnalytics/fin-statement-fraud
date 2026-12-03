"""Pull Audit Analytics AAER respondents (with CIK) from WRDS."""
import os
import wrds
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent

db = wrds.Connection(wrds_username=os.environ["WRDS_USERNAME"])

q = """
SELECT
    a.aaer_event_key,
    a.first_release_number,
    a.first_release_date,
    a.violation_start_year,
    a.violation_end_year,
    r.cik,
    r.company_name
FROM audit.feed91_aaer a
JOIN audit.f91_feed91_respondent r ON a.first_release_fkey = r.aaer_release_fkey
WHERE r.cik IS NOT NULL AND r.type = 'Entity'
ORDER BY a.first_release_date DESC
"""
df = db.raw_sql(q, date_cols=["first_release_date"])
db.close()

print(f"Total entity-CIK records: {len(df)}")
print(f"Unique CIKs: {df['cik'].nunique()}")
print(f"With violation_start_year: {df['violation_start_year'].notna().sum()}")
print(f"With violation_end_year:   {df['violation_end_year'].notna().sum()}")
print()

df["release_year"] = df["first_release_date"].dt.year
print("Release year distribution:")
print(df["release_year"].value_counts().sort_index().to_string())
print()
print("Violation start year distribution (where available):")
print(df["violation_start_year"].dropna().astype(int).value_counts().sort_index().to_string())

out = ROOT / "data" / "labels" / "aaer_audit_analytics_raw.csv"
df.to_csv(out, index=False)
print(f"\nSaved {len(df)} rows to {out}")
