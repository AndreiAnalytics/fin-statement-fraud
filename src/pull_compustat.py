"""Pull Compustat annual fundamentals with CIK from WRDS into data/processed/compustat_labeled.csv."""
import os
import wrds
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUT  = ROOT / "data" / "processed" / "compustat_labeled.csv"

WRDS_USER = os.environ["WRDS_USERNAME"]

FUNDA_COLS = """
    f.gvkey, f.fyear, f.datadate, f.sich AS sic,
    f.sale,   -- revenues / net sales
    f.rect,   -- accounts receivable
    f.cogs,   -- cost of goods sold
    f.at,     -- total assets
    f.act,    -- current assets
    f.ppegt,  -- gross PP&E
    f.dp,     -- depreciation & amortization
    f.xsga,   -- SG&A expense
    f.lct,    -- current liabilities
    f.lt,     -- total liabilities
    f.dltt,   -- long-term debt
    f.dlc,    -- debt in current liabilities
    f.ni,     -- net income
    f.ib,     -- income before extraordinary items
    f.oancf AS cfo,  -- operating cash flow
    f.invt,   -- inventories
    f.che,    -- cash & equivalents
    f.csho,   -- common shares outstanding
    f.prcc_f, -- fiscal year-end price
    f.ceq,    -- common equity
    f.re,     -- retained earnings
    f.txt,    -- income taxes
    f.xint,   -- interest expense
    f.sstk,   -- sale of common stock
    f.dltis,  -- issuance of long-term debt
    f.pstk,   -- preferred stock
    f.txp,    -- income taxes payable
    f.ivao,   -- other investments
    f.ivst,   -- short-term investments
    f.ap,     -- accounts payable
    f.exchg,  -- stock exchange code
    c.cik,
    c.conm AS company_name,
    c.loc
"""

QUERY = f"""
    SELECT {FUNDA_COLS}
    FROM comp.funda f
    JOIN comp.company c ON f.gvkey = c.gvkey
    WHERE f.indfmt  = 'INDL'
      AND f.datafmt = 'STD'
      AND f.popsrc  = 'D'
      AND f.consol  = 'C'
      AND f.fyear BETWEEN 1990 AND 2026
      AND f.at > 0
      AND f.sale IS NOT NULL
      AND c.loc = 'USA'
"""

def main(force=False):
    if OUT.exists() and not force:
        print(f"Already cached at {OUT} — skipping WRDS pull. Pass force=True to re-pull.")
        df = pd.read_csv(OUT)
        print(f"Loaded: {df.shape}, fraud: {int(df['misstate'].sum())}")
        return

    print("Connecting to WRDS...")
    db = wrds.Connection(wrds_username=WRDS_USER)

    print("Pulling comp.funda (this takes ~2 min)...")
    df = db.raw_sql(QUERY, date_cols=["datadate"])
    db.close()

    print(f"Raw pull: {len(df):,} rows, {df['gvkey'].nunique():,} companies")

    df = df.drop_duplicates(subset=["gvkey", "fyear"])
    df["cik"] = pd.to_numeric(df["cik"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["cik"])
    df["fyear"] = df["fyear"].astype(int)

    print(f"After dedup + CIK filter: {len(df):,} rows, {df['cik'].nunique():,} CIKs")

    aaer = pd.read_csv(ROOT / "data" / "labels" / "AAER_firm_year.csv")
    aaer = aaer.rename(columns={"CIK": "cik", "YEARA": "fyear"})
    aaer["cik"] = pd.to_numeric(aaer["cik"], errors="coerce").astype("Int64")
    aaer["fyear"] = aaer["fyear"].astype(int)
    aaer["misstate"] = 1
    aaer_labels = aaer[["cik", "fyear", "misstate"]].drop_duplicates()

    df = df.merge(aaer_labels, on=["cik", "fyear"], how="left")
    df["misstate"] = df["misstate"].fillna(0).astype(int)

    fraud_count = df["misstate"].sum()
    print(f"Fraud labels merged: {fraud_count} firm-years")

    beneish = ["rect", "sale", "cogs", "at", "act", "ppegt", "dp", "xsga", "lct", "lt", "dltt"]
    df["has_all_beneish"] = df[beneish].notna().all(axis=1)
    pct = df["has_all_beneish"].mean() * 100
    fraud_complete = int(((df["misstate"] == 1) & df["has_all_beneish"]).sum())
    print(f"Rows with all Beneish vars: {df['has_all_beneish'].sum():,} ({pct:.1f}%)")
    print(f"Fraud labels in complete rows: {fraud_complete}")
    print()
    print("Null % in Beneish cols:")
    for c in beneish:
        print(f"  {c:8s}: {df[c].isnull().mean()*100:.1f}%")

    print()
    print("Fraud by year:")
    print(df[df["misstate"] == 1].groupby("fyear").size().to_string())

    df.drop(columns=["has_all_beneish"], inplace=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\nSaved: {OUT}")
    print(f"Shape: {df.shape}")

if __name__ == "__main__":
    main()
