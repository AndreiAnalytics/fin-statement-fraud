"""Coverage overlap between the Bao et al. (2020) and Audit Analytics fraud labels."""
import pandas as pd
import numpy as np
from pathlib import Path

ROOT  = Path(__file__).parent.parent
SEP   = "-" * 70

panel = pd.read_csv(ROOT / "data" / "processed" / "compustat_crsp_labeled.csv",
                    usecols=["cik", "fyear", "company_name"])
panel["cik"] = pd.to_numeric(panel["cik"], errors="coerce").astype("Int64")
panel_pairs  = set(zip(panel["cik"], panel["fyear"]))
panel_ciks   = panel.groupby("cik")["company_name"].first()
print(f"Panel: {len(panel):,} rows, {panel['cik'].nunique():,} CIKs")

bao = pd.read_csv(ROOT / "data" / "labels" / "AAER_firm_year.csv")
bao = bao.rename(columns={"CIK": "cik", "YEARA": "fyear"})
bao["cik"]   = pd.to_numeric(bao["cik"], errors="coerce").astype("Int64")
bao["fyear"] = bao["fyear"].astype(int)
bao = bao[["cik", "fyear"]].dropna().drop_duplicates()
bao_in_panel = bao[bao.apply(lambda r: (r["cik"], r["fyear"]) in panel_pairs, axis=1)]
print(f"\nBao raw: {len(bao)} firm-years, {bao['cik'].nunique()} companies")
print(f"Bao in panel: {len(bao_in_panel)} firm-years, {bao_in_panel['cik'].nunique()} companies")

aa_raw = pd.read_csv(ROOT / "data" / "labels" / "aaer_audit_analytics_raw.csv",
                     parse_dates=["first_release_date"])
aa_raw["cik"] = pd.to_numeric(aa_raw["cik"], errors="coerce").astype("Int64")

rows = []
for _, r in aa_raw.iterrows():
    cik = r["cik"]
    if pd.isna(cik):
        continue
    start, end = r["violation_start_year"], r["violation_end_year"]
    if pd.notna(start) and pd.notna(end):
        for y in range(int(start), int(end) + 1):
            rows.append({"cik": cik, "fyear": y})
    elif pd.notna(start):
        rows.append({"cik": cik, "fyear": int(start)})
    elif pd.notna(r["first_release_date"]):
        rows.append({"cik": cik, "fyear": r["first_release_date"].year})

aa = pd.DataFrame(rows).drop_duplicates()
aa_in_panel = aa[aa.apply(lambda r: (r["cik"], r["fyear"]) in panel_pairs, axis=1)]
print(f"\nAudit Analytics raw: {len(aa)} firm-years, {aa['cik'].nunique()} companies")
print(f"Audit Analytics in panel: {len(aa_in_panel)} firm-years, {aa_in_panel['cik'].nunique()} companies")

bao_pairs = set(zip(bao_in_panel["cik"], bao_in_panel["fyear"]))
aa_pairs  = set(zip(aa_in_panel["cik"],  aa_in_panel["fyear"]))

both      = bao_pairs & aa_pairs
bao_only  = bao_pairs - aa_pairs
aa_only   = aa_pairs  - bao_pairs

print(f"\n{SEP}")
print("OVERLAP ANALYSIS (firm-years in panel):")
print(f"  In BOTH sources:         {len(both):>5,}")
print(f"  BAO only (AA misses):    {len(bao_only):>5,}")
print(f"  AA only  (Bao misses):   {len(aa_only):>5,}")
print(f"  Union (total unique):    {len(both | bao_only | aa_only):>5,}")

print(f"\n{SEP}")
print("a) BAO-ONLY firm-years (in panel, not in Audit Analytics):")
bao_only_df = pd.DataFrame(list(bao_only), columns=["cik","fyear"]).sort_values(["cik","fyear"])
bao_only_df["company"] = bao_only_df["cik"].map(panel_ciks)
print(f"   {len(bao_only_df)} firm-years across {bao_only_df['cik'].nunique()} companies")
print(f"\n   By year:")
print(bao_only_df.groupby("fyear").size().to_string())
print(f"\n   Companies (first 20):")
co_bao = bao_only_df.groupby("cik").agg(
    company=("company","first"), n_years=("fyear","count"),
    yr_min=("fyear","min"), yr_max=("fyear","max")
).sort_values("n_years", ascending=False)
print(co_bao.head(20).to_string())

print(f"\n{SEP}")
print("b) AUDIT ANALYTICS-ONLY firm-years (in panel, not in Bao):")
aa_only_df = pd.DataFrame(list(aa_only), columns=["cik","fyear"]).sort_values(["cik","fyear"])
aa_only_df["company"] = aa_only_df["cik"].map(panel_ciks)
print(f"   {len(aa_only_df)} firm-years across {aa_only_df['cik'].nunique()} companies")
print(f"\n   By year:")
print(aa_only_df.groupby("fyear").size().to_string())
print(f"\n   Companies (first 20):")
co_aa = aa_only_df.groupby("cik").agg(
    company=("company","first"), n_years=("fyear","count"),
    yr_min=("fyear","min"), yr_max=("fyear","max")
).sort_values("n_years", ascending=False)
print(co_aa.head(20).to_string())

print(f"\n{SEP}")
print("c) DISAGREEMENTS — same CIK, year ranges differ between sources:")

bao_co  = bao_in_panel.groupby("cik")["fyear"].apply(set)
aa_co   = aa_in_panel.groupby("cik")["fyear"].apply(set)
shared_ciks = set(bao_co.index) & set(aa_co.index)

disagreements = []
for cik in shared_ciks:
    b_yrs = bao_co[cik]
    a_yrs = aa_co[cik]
    if b_yrs != a_yrs:
        disagreements.append({
            "cik": cik,
            "company": panel_ciks.get(cik, "?"),
            "bao_years": sorted(b_yrs),
            "aa_years":  sorted(a_yrs),
            "bao_only_yrs": sorted(b_yrs - a_yrs),
            "aa_only_yrs":  sorted(a_yrs - b_yrs),
        })

print(f"   CIKs in both sources: {len(shared_ciks)}")
print(f"   CIKs with year disagreements: {len(disagreements)}")
if disagreements:
    dis_df = pd.DataFrame(disagreements).sort_values("cik")
    print(f"\n   Full disagreement list:")
    for _, row in dis_df.iterrows():
        print(f"\n   CIK {row['cik']} — {row['company']}")
        print(f"     Bao years:  {row['bao_years']}")
        print(f"     AA years:   {row['aa_years']}")
        print(f"     Bao-only:   {row['bao_only_yrs']}")
        print(f"     AA-only:    {row['aa_only_yrs']}")

print(f"\n{SEP}")
print("VERDICT:")
print(f"  Bao is UNIQUE for {len(bao_only)} firm-years ({bao_only_df['cik'].nunique()} cos) "
      f"— years {bao_only_df['fyear'].min()}-{bao_only_df['fyear'].max()}")
print(f"  AA  is UNIQUE for {len(aa_only)} firm-years ({aa_only_df['cik'].nunique()} cos) "
      f"— years {aa_only_df['fyear'].min()}-{aa_only_df['fyear'].max()}")
print(f"  Both agree on {len(both)} firm-years")
print(f"  {len(disagreements)} companies have the same CIK but different year ranges")
