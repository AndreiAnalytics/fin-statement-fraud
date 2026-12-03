"""Pull Compustat annual data linked to CRSP, keep NYSE/AMEX/Nasdaq common shares, attach fraud labels.

Writes data/processed/compustat_crsp_labeled.csv. Skips the pull if the file exists; pass --force to re-pull.
"""
import sys
import os
import wrds
import pandas as pd
import numpy as np
from pathlib import Path

ROOT   = Path(__file__).parent.parent
OUT    = ROOT / "data" / "processed" / "compustat_crsp_labeled.csv"
LABELS = ROOT / "data" / "labels" / "fraud_labels_final.csv"

WRDS_USER = os.environ["WRDS_USERNAME"]
FORCE     = "--force" in sys.argv

if OUT.exists() and not FORCE:
    print(f"Already cached: {OUT}  (pass --force to re-pull)")
    df = pd.read_csv(OUT)
    print(f"Shape: {df.shape}  |  fraud: {int(df['misstate'].sum())}")
    sys.exit(0)

print("Connecting to WRDS...")
db = wrds.Connection(wrds_username=WRDS_USER)

QUERY = """
WITH crsp_filter AS (
    -- unique permno per gvkey, restricted to common shares on NYSE/AMEX/Nasdaq
    -- use the primary link and the date range of the fiscal year end
    SELECT DISTINCT
        lnk.gvkey,
        lnk.lpermno   AS permno,
        lnk.linkdt,
        COALESCE(lnk.linkenddt, CURRENT_DATE) AS linkenddt
    FROM crsp.ccmxpf_lnkhist lnk
    WHERE lnk.linktype IN ('LC', 'LU', 'LS')
      AND lnk.linkprim IN ('P', 'C')
)
SELECT
    -- identifiers
    f.gvkey,
    f.fyear,
    f.datadate,
    f.fyr,
    f.sich         AS sic,
    f.exchg,
    c.cik,
    f.tic          AS ticker,
    c.conm         AS company_name,
    cf.permno,
    mse.exchcd,
    mse.shrcd,

    -- Beneish Tier-1 raw inputs
    f.sale,
    f.rect,
    f.cogs,
    f.at,
    f.act,
    f.ppegt,
    f.ppent,
    f.dp,
    f.xsga,
    f.lct,
    f.lt,
    f.dltt,
    f.dlc,
    f.ni,
    f.ib,
    f.oancf        AS cfo,
    f.invt,

    -- Tier-2 extras
    f.che,
    f.csho,
    f.prcc_f,
    f.ceq,
    f.re,
    f.txt,
    f.xint,
    f.sstk,
    f.dltis,
    f.pstk,
    f.txp,
    f.ivao,
    f.ivst,
    f.ap,
    f.capx,
    f.xrd,
    f.gp,
    f.ebitda,
    f.revt,
    f.seq,
    f.txditc,
    f.ibc,
    f.dpc

FROM comp.funda f

-- link to CRSP
JOIN crsp_filter cf
    ON  f.gvkey = cf.gvkey
    AND f.datadate BETWEEN cf.linkdt AND cf.linkenddt

-- share-type + exchange filter: common shares on NYSE(1), AMEX(2), Nasdaq(3)
JOIN crsp.msenames mse
    ON  cf.permno  = mse.permno
    AND mse.shrcd  IN (10, 11)
    AND mse.exchcd IN (1, 2, 3)
    AND f.datadate BETWEEN mse.namedt AND COALESCE(mse.nameendt, CURRENT_DATE)

-- CIK + company metadata
JOIN comp.company c ON f.gvkey = c.gvkey

WHERE f.indfmt  = 'INDL'
  AND f.datafmt = 'STD'
  AND f.popsrc  = 'D'
  AND f.consol  = 'C'
  AND f.fyear   BETWEEN 1990 AND 2026
  AND f.at      > 0
  AND f.sale    IS NOT NULL
  AND c.loc     = 'USA'
"""

print("Pulling Compustat + CRSP link (~2-3 min)...")
df = db.raw_sql(QUERY, date_cols=["datadate"])
db.close()
print(f"Raw pull: {len(df):,} rows, {df['gvkey'].nunique():,} companies")

# a gvkey-year can link to several PERMNOs; keep one row
df = df.sort_values(["gvkey", "fyear", "datadate"]).drop_duplicates(
    subset=["gvkey", "fyear"], keep="last"
)
df["cik"] = pd.to_numeric(df["cik"], errors="coerce").astype("Int64")
df = df.dropna(subset=["cik"])
df["fyear"] = df["fyear"].astype(int)
print(f"After dedup + CIK filter: {len(df):,} rows, {df['cik'].nunique():,} CIKs")

labels = pd.read_csv(LABELS)
labels["cik"]    = pd.to_numeric(labels["cik"], errors="coerce").astype("Int64")
labels["fyear"]  = labels["fyear"].astype(int)
labels["misstate"] = 1
labels = labels[["cik", "fyear", "misstate", "source"]].drop_duplicates(["cik", "fyear"])

df = df.merge(labels, on=["cik", "fyear"], how="left")
df["misstate"] = df["misstate"].fillna(0).astype(int)
df["source"]   = df["source"].fillna("")

fraud = int(df["misstate"].sum())
print(f"Fraud labels merged: {fraud} firm-years ({fraud/len(df)*100:.3f}%)")

beneish = ["rect", "sale", "cogs", "at", "act", "ppegt", "dp", "xsga", "lct", "lt", "dltt"]
complete = df[beneish].notna().all(axis=1).sum()
print(f"Rows with all Beneish vars: {complete:,} ({complete/len(df)*100:.1f}%)")
print(f"Fraud in complete rows:     {int(((df['misstate']==1) & df[beneish].notna().all(axis=1)).sum())}")
print()
print("Null rates (key vars):")
for c in beneish:
    print(f"  {c:8s}: {df[c].isnull().mean()*100:.1f}%")
print()
print("Fraud by year (2010+):")
print(df[df["fyear"] >= 2010].groupby("fyear").agg(
    n=("misstate", "count"), fraud=("misstate", "sum")
).to_string())

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)
print(f"\nSaved: {OUT}")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
