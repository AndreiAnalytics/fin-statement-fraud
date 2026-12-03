"""Build data/labels/fraud_labels_final.csv from Bao et al. (2020) and Audit Analytics AAERs.

Only company-years present in the Compustat panel are kept.
"""
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent

panel = pd.read_csv(ROOT / "data" / "processed" / "compustat_labeled.csv",
                    usecols=["cik", "fyear"])
panel["cik"] = panel["cik"].astype("Int64")
panel_pairs = set(zip(panel["cik"], panel["fyear"]))
panel_ciks  = set(panel["cik"])
print(f"Panel: {len(panel):,} rows, {len(panel_ciks):,} CIKs")

bao = pd.read_csv(ROOT / "data" / "labels" / "AAER_firm_year.csv")
bao = bao.rename(columns={"CIK": "cik", "YEARA": "fyear"})
bao["cik"]   = pd.to_numeric(bao["cik"],   errors="coerce").astype("Int64")
bao["fyear"] = bao["fyear"].astype(int)
bao["source"] = "bao2020"
bao = bao[["cik", "fyear", "source"]].dropna()
print(f"Bao et al.: {len(bao)} firm-years, {bao['cik'].nunique()} companies")

aa = pd.read_csv(ROOT / "data" / "labels" / "aaer_audit_analytics_raw.csv",
                 parse_dates=["first_release_date"])
aa["cik"] = pd.to_numeric(aa["cik"], errors="coerce").astype("Int64")

rows = []
for _, r in aa.iterrows():
    cik = r["cik"]
    if pd.isna(cik):
        continue

    start = r["violation_start_year"]
    end   = r["violation_end_year"]

    if pd.notna(start) and pd.notna(end):
        for y in range(int(start), int(end) + 1):
            rows.append({"cik": cik, "fyear": y, "source": "audit_analytics"})
    elif pd.notna(start):
        rows.append({"cik": cik, "fyear": int(start), "source": "audit_analytics"})
    else:
        # no violation years reported: fall back to the AAER release year
        if pd.notna(r["first_release_date"]):
            y = r["first_release_date"].year
            rows.append({"cik": cik, "fyear": y, "source": "audit_analytics_approx"})

aa_expanded = pd.DataFrame(rows)
print(f"Audit Analytics expanded: {len(aa_expanded)} firm-years, {aa_expanded['cik'].nunique()} companies")

combined = pd.concat([aa_expanded, bao], ignore_index=True)
# AA rows come first, so AA wins where both sources label a company-year
combined  = combined.drop_duplicates(subset=["cik", "fyear"])
print(f"Combined (before panel filter): {len(combined)} firm-years")

in_panel = combined.apply(lambda r: (r["cik"], r["fyear"]) in panel_pairs, axis=1)
labels   = combined[in_panel].copy()
dropped  = combined[~in_panel].copy()

print(f"In panel:    {len(labels)} firm-years, {labels['cik'].nunique()} companies")
print(f"Not in panel:{len(dropped)} firm-years (private/foreign/delisted)")
print()
print("By source:")
print(labels["source"].value_counts().to_string())
print()
print("By year:")
print(labels.groupby("fyear").size().to_string())

out = ROOT / "data" / "labels" / "fraud_labels_final.csv"
labels.to_csv(out, index=False)
print(f"\nSaved {len(labels)} fraud firm-years to {out}")

bao_pairs = set(zip(bao["cik"], bao["fyear"]))
new = labels[labels.apply(lambda r: (r["cik"], r["fyear"]) not in bao_pairs, axis=1)]
print(f"\nNet NEW labels from Audit Analytics (not in Bao): {len(new)}")
print(new.groupby("fyear").size().to_string())
