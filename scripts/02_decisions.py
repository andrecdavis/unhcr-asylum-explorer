#!/usr/bin/env python3
"""Profile and summarise UNHCR asylum decisions 1951-2025.

Writes to outputs/ and figures/.
"""
import re
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("UNHCR_DATA_DIR", REPO.parent))  # folder holding the raw CSVs
SRC = DATA / "asylum_decisions_1951_2025.csv"
OUT = REPO / "outputs"
FIG = REPO / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 300)

NUM = ["Dec recognized", "dec other", "dec rejected", "dec closed", "dec total"]
OUTCOMES = ["Dec recognized", "dec other", "dec rejected", "dec closed"]
KEY = ["Year", "Country of Asylum", "Country of Origin", "Procedure Type", "Dec level", "Dec pc"]
THRESH = 10_000
MIN_ORIGIN_ASYLUM = 1_000
RECENT = 2015
ISO_PAT = r"^[A-Z]{3}$"


def section(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def add_rates(t):
    """Add substantive count and rates to a table with outcome sums."""
    t = t.copy()
    sub = t["dec recognized"] + t["dec other"] + t["dec rejected"]
    t["substantive"] = sub
    t["recognition_rate"] = t["dec recognized"] / sub.replace(0, np.nan)
    t["protection_rate"] = (t["dec recognized"] + t["dec other"]) / sub.replace(0, np.nan)
    t["closed_share"] = t["dec closed"] / t["dec total"].replace(0, np.nan)
    return t


def rate_table(df, keycol, from_year=None, min_sub=THRESH):
    d = df if from_year is None else df[df["Year"] >= from_year]
    t = add_rates(d.groupby(keycol)[NUM].sum()).reset_index()
    t = t[t["substantive"] >= min_sub].sort_values("protection_rate", ascending=False)
    return t


# ---------------------------------------------------------------- load
df = pd.read_csv(SRC)
df = df.rename(columns={"Dec recognized": "dec recognized"})
NUM = ["dec recognized", "dec other", "dec rejected", "dec closed", "dec total"]
OUTCOMES = ["dec recognized", "dec other", "dec rejected", "dec closed"]

# ---------------------------------------------------------------- 1. data quality
section("1. DATA QUALITY")
print("shape:", df.shape)
print("\ndtypes:\n" + df.dtypes.to_string())
print("\nnulls per column:\n" + df.isna().sum().to_string())

for c in NUM + ["Year"]:
    if not pd.api.types.is_numeric_dtype(df[c]):
        coerced = pd.to_numeric(df[c], errors="coerce")
        bad = df[c][coerced.isna() & df[c].notna()]
        print(f"\n{c}: non-numeric values {len(bad)}; examples {bad.unique()[:10]}")
        df[c] = coerced

print(f"\nYear range: {int(df['Year'].min())} to {int(df['Year'].max())}")

rpy = (
    df.groupby("Year")
    .agg(rows=("Year", "size"), dec_total=("dec total", "sum"),
         countries_asylum=("Country of Asylum", "nunique"),
         origins=("Country of Origin", "nunique"))
    .reset_index()
)
rpy.to_csv(OUT / "02_rows_per_year.csv", index=False)
print("\nRows per year (all years):")
print(rpy.to_string(index=False))

for c in ["Procedure Type", "Dec level", "Dec pc"]:
    print(f"\nDistinct values, {c}:")
    print(df[c].value_counts(dropna=False).to_string())

exact_dup = df.duplicated().sum()
key_dup_rows = df.duplicated(subset=KEY, keep=False).sum()
key_dup_extra = df.duplicated(subset=KEY).sum()
print(f"\nExact full-row duplicates (extra copies): {exact_dup}")
print(f"Rows sharing a full key {KEY} with another row: {key_dup_rows}; extra copies: {key_dup_extra}")
if key_dup_rows:
    print(df[df.duplicated(subset=KEY, keep=False)].sort_values(KEY).head(20).to_string())

print("\nNegative values per numeric column:")
for c in NUM:
    print(f"  {c}: {(df[c] < 0).sum()} (min {df[c].min()})")

complete = df[NUM].notna().all(axis=1)
diff = df["dec total"] - df[OUTCOMES].sum(axis=1)
mis = complete & (diff != 0)
print(f"\nRows with all numeric fields present: {complete.sum()} of {len(df)}")
print(f"Rows where recognized+other+rejected+closed != dec total: {mis.sum()} "
      f"({mis.sum() / complete.sum():.2%} of complete rows)")
if mis.any():
    d = diff[mis]
    print(f"  diff (dec total - outcomes): sum {d.sum():,.0f}; sum of |diff| {d.abs().sum():,.0f}")
    print(f"  diff min {d.min():,.0f}, median {d.median():,.0f}, max {d.max():,.0f}")
    print(f"  rows dec total > outcomes: {(d > 0).sum()}; dec total < outcomes: {(d < 0).sum()}")
    print(f"  rows where |diff| > 0 among these, with dec total = 0: {(df.loc[mis, 'dec total'] == 0).sum()}")
    (df[mis].assign(diff=d)
     .reindex(d.abs().sort_values(ascending=False).index)
     .head(50).to_csv(OUT / "02_sum_mismatch_top50.csv", index=False))
print(f"dec total, all rows: {df['dec total'].sum():,.0f}")

iso_rows = []
for name_col, iso_col in [("Country of Asylum", "Country of Asylum ISO"),
                          ("Country of Origin", "Country of Origin ISO")]:
    s = df[iso_col].fillna("").astype(str)
    odd = ~s.str.match(ISO_PAT)
    print(f"\n{iso_col}: non-standard (null or not 3 uppercase letters) rows: {odd.sum()}")
    grp = (df[odd].groupby([name_col, iso_col], dropna=False).size()
           .rename("rows").reset_index().sort_values("rows", ascending=False))
    print(grp.head(30).to_string(index=False))
    grp.insert(0, "column", iso_col)
    iso_rows.append(grp)
pd.concat(iso_rows).to_csv(OUT / "02_iso_nonstandard.csv", index=False)

# ---------------------------------------------------------------- 2. double counting
section("2. DOUBLE COUNTING RISK (share of dec total)")
total_dec = df["dec total"].sum()
for col, slug in [("Dec level", "dec_level"), ("Dec pc", "dec_pc")]:
    t = (df.groupby(col, dropna=False)["dec total"]
         .agg(dec_total="sum", rows="size").reset_index())
    t["share_of_dec_total"] = t["dec_total"] / total_dec
    t = t.sort_values("dec_total", ascending=False)
    t.to_csv(OUT / f"02_share_by_{slug}.csv", index=False)
    print(f"\nBy {col}:")
    print(t.to_string(index=False))

# ---------------------------------------------------------------- 3. global per year
section("3. GLOBAL OUTCOMES AND RATES PER YEAR")
glob = add_rates(df.groupby("Year")[NUM].sum()).reset_index()
glob.to_csv(OUT / "02_global_by_year.csv", index=False)
print(glob.to_string(index=False))
overall = add_rates(pd.DataFrame([df[NUM].sum()]))
print("\nOverall (all years):")
print(overall.T.to_string())
overall.to_csv(OUT / "02_global_overall.csv", index=False)

# ---------------------------------------------------------------- 4. country tables
section("4. RATES BY COUNTRY (threshold: >=10,000 substantive decisions)")
tables = {
    "02_asylum_country_all_time.csv": rate_table(df, "Country of Asylum"),
    "02_asylum_country_2015plus.csv": rate_table(df, "Country of Asylum", RECENT),
    "02_origin_country_all_time.csv": rate_table(df, "Country of Origin"),
    "02_origin_country_2015plus.csv": rate_table(df, "Country of Origin", RECENT),
}
for fname, t in tables.items():
    t.to_csv(OUT / fname, index=False)
    print(f"\n{fname}: {len(t)} countries (sorted by protection_rate desc)")
    print(t[["Country of Asylum" if "asylum" in fname else "Country of Origin",
             "substantive", "dec total", "protection_rate", "recognition_rate",
             "closed_share"]].to_string(index=False))

# ---------------------------------------------------------------- 5. origin x asylum
section(f"5. TOP 6 ORIGINS (since {RECENT}) x TOP 10 ASYLUM COUNTRIES")
recent = df[df["Year"] >= RECENT]
origin_vol = recent.groupby("Country of Origin")["dec total"].sum().sort_values(ascending=False)
top6 = origin_vol.head(6).index.tolist()
print("Top 6 origins by dec total since", RECENT, ":")
print(origin_vol.head(6).to_string())
parts = []
for o in top6:
    t = add_rates(recent[recent["Country of Origin"] == o]
                  .groupby("Country of Asylum")[NUM].sum()).reset_index()
    t = t[t["substantive"] >= MIN_ORIGIN_ASYLUM].sort_values("substantive", ascending=False).head(10)
    t.insert(0, "Country of Origin", o)
    parts.append(t)
origin_asylum = pd.concat(parts, ignore_index=True)
origin_asylum.to_csv(OUT / "02_top6_origins_by_asylum_2015plus.csv", index=False)
print(origin_asylum[["Country of Origin", "Country of Asylum", "substantive",
                     "protection_rate", "recognition_rate"]].to_string(index=False))

# ---------------------------------------------------------------- 6. figures
section("6. FIGURES")
labels = {"dec recognized": "Recognized", "dec other": "Other protection",
          "dec rejected": "Rejected", "dec closed": "Closed without decision"}

fig, ax = plt.subplots(figsize=(13, 6))
bottom = np.zeros(len(glob))
for c in OUTCOMES:
    vals = glob[c].fillna(0).to_numpy()
    ax.bar(glob["Year"], vals, bottom=bottom, label=labels[c], width=0.9)
    bottom += vals
ax.set_title("Global asylum decisions by outcome, per year")
ax.set_xlabel("Year")
ax.set_ylabel("Decisions (dec total units)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "02_global_outcomes_by_year.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(glob["Year"], glob["recognition_rate"], label="Recognition rate", lw=2)
ax.plot(glob["Year"], glob["protection_rate"], label="Total protection rate", lw=2)
ax.set_ylim(0, 1)
ax.set_title("Global recognition and total protection rate per year")
ax.set_xlabel("Year")
ax.set_ylabel("Share of substantive decisions")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "02_global_rates_by_year.png", dpi=150)
plt.close(fig)

top20 = (add_rates(recent.groupby("Country of Asylum")[NUM].sum()).reset_index()
         .sort_values("substantive", ascending=False).head(20))
top20.to_csv(OUT / "02_top20_asylum_2015plus.csv", index=False)
print("Top 20 asylum countries by substantive decisions since", RECENT)
print(top20[["Country of Asylum", "substantive", "protection_rate"]].to_string(index=False))

plot = top20.sort_values("protection_rate")
fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(plot["Country of Asylum"], plot["protection_rate"])
for y, (v, n) in enumerate(zip(plot["protection_rate"], plot["substantive"])):
    ax.text(v + 0.005, y, f"{v:.0%}  (n={n:,.0f})", va="center", fontsize=8)
ax.set_xlim(0, 1.25)
ax.set_xlabel("Total protection rate (recognized + other) / substantive")
ax.set_title(f"Protection rate, top 20 asylum countries by volume, {RECENT}-latest")
fig.tight_layout()
fig.savefig(FIG / "02_top20_asylum_protection_2015plus.png", dpi=150)
plt.close(fig)

print("\nFiles written:")
for p in sorted(list(OUT.glob("02_*")) + list(FIG.glob("02_*"))):
    print("  ", p.relative_to(REPO))
