"""Missingness of the Beneish inputs and fraud-label coverage by year in the Compustat-CRSP panel."""
import pandas as pd
import numpy as np

df = pd.read_csv("data/processed/compustat_crsp_labeled.csv")

beneish = ["rect", "sale", "cogs", "at", "act", "ppegt", "dp", "xsga", "lct", "lt", "dltt"]
problem = ["act", "ppegt", "xsga", "lct"]

SEP = "-" * 65

print(SEP)
print("1. WHY 30% INCOMPLETE - which combos of nulls")
for c in problem:
    null_n = df[c].isnull().sum()
    others = [x for x in beneish if x != c]
    would_complete = (df[others].notna().all(axis=1) & df[c].isnull()).sum()
    print(f"  {c:8s}: {df[c].isnull().mean()*100:5.1f}% null  "
          f"  ({would_complete:,} rows blocked only by this col)")

print(SEP)
print("2. ppent vs ppegt (net vs gross PP&E)")
print(f"  ppegt null: {df['ppegt'].isnull().mean()*100:.1f}%")
print(f"  ppent null: {df['ppent'].isnull().mean()*100:.1f}%")
has_ppent_not_ppegt = (df['ppent'].notna() & df['ppegt'].isnull()).sum()
print(f"  Rows where ppent available but ppegt missing: {has_ppent_not_ppegt:,}")

df["ppegt_filled"] = df["ppegt"].fillna(df["ppent"])
beneish_v2 = ["rect","sale","cogs","at","act","ppegt_filled","dp","xsga","lct","lt","dltt"]
complete_v2 = df[beneish_v2].notna().all(axis=1).sum()
print(f"  Complete rows with ppent fallback: {complete_v2:,} ({complete_v2/len(df)*100:.1f}%)")

print(SEP)
print("3. WHICH SIC SECTORS DRIVE MISSINGNESS")
df["sic2"] = (df["sic"].astype(float) // 100).astype("Int64")
df["complete"] = df[beneish].notna().all(axis=1)

sic_stats = df.groupby("sic2").agg(
    n=("complete","count"),
    complete_pct=("complete","mean"),
    fraud=("misstate","sum")
).assign(complete_pct=lambda x: (x["complete_pct"]*100).round(1))
sic_stats = sic_stats[sic_stats["n"] > 200].sort_values("complete_pct")
print(sic_stats.head(15).to_string())

print(SEP)
print("4. act/lct - do some companies NEVER report them?")
never_act = df.groupby("gvkey")["act"].apply(lambda x: x.isna().all())
print(f"  Companies that NEVER report act: {never_act.sum():,} ({never_act.mean()*100:.1f}%)")
never_lct = df.groupby("gvkey")["lct"].apply(lambda x: x.isna().all())
print(f"  Companies that NEVER report lct: {never_lct.sum():,} ({never_lct.mean()*100:.1f}%)")
never_xsga = df.groupby("gvkey")["xsga"].apply(lambda x: x.isna().all())
print(f"  Companies that NEVER report xsga: {never_xsga.sum():,} ({never_xsga.mean()*100:.1f}%)")

print(SEP)
print("5. FULL FRAUD COVERAGE BY YEAR")
yr = df.groupby("fyear").agg(
    n         = ("misstate","count"),
    fraud     = ("misstate","sum"),
    fraud_pct = ("misstate","mean")
)
yr["fraud_pct"] = (yr["fraud_pct"]*100).round(3)
yr["complete_fraud"] = df[df["complete"]].groupby("fyear")["misstate"].sum()
print(yr.to_string())

print(SEP)
print("6. TEST PERIOD (2016-2024) FRAUD SUMMARY")
test = df[df["fyear"] >= 2016]
print(f"  Test rows: {len(test):,}")
print(f"  Test fraud labels: {int(test['misstate'].sum())}")
print(f"  Sources: {test[test['misstate']==1]['source'].value_counts().to_string()}")
