"""Data profiling and aggregates for asylum_applications_1951_2025.csv.

Writes to outputs/ and figures/.
"""
import re
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("UNHCR_DATA_DIR", REPO.parent))  # folder holding the raw CSVs
SRC = DATA / "asylum_applications_1951_2025.csv"
OUT = REPO / "outputs"
FIG = REPO / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

CODE_COLS = ["Procedure Type", "Application type", "Decision level", "App_pc"]
ISO_COLS = ["Country of Asylum ISO", "Country of Origin ISO"]
NAME_COLS = ["Country of Asylum", "Country of Origin"]
KEY = ["Year", "Country of Asylum ISO", "Country of Origin ISO"]
SUSPECT_ISO = {"UNK", "STA", "-", "XXA"}


def hdr(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


# ---------------------------------------------------------------- load
# Read everything as text so that "NA" (a valid code) is not turned into NaN.
raw = pd.read_csv(SRC, dtype=str, keep_default_na=False)
print(f"Source: {SRC.name}")
print(f"Shape: {raw.shape}")

# ---------------------------------------------------------------- 1. data quality
hdr("1. DATA QUALITY")
print("Dtypes as read (all text, keep_default_na=False):")
print(raw.dtypes.to_string())

print("\nEmpty-string / whitespace-only cells per column:")
empties = {c: int((raw[c].str.strip() == "").sum()) for c in raw.columns}
print(pd.Series(empties).to_string())

# Typed copy
df = raw.copy()
for c in df.columns:
    df[c] = df[c].str.strip()
df.loc[df["Applied"] == "", "Applied"] = None  # treat empties as missing
year_num = pd.to_numeric(df["Year"], errors="coerce")
print(f"\nYear non-numeric: {int(year_num.isna().sum())}")
df["Year"] = year_num.astype("Int64")
applied_str = df["Applied"]
applied_num = pd.to_numeric(applied_str, errors="coerce")
bad_applied = applied_str.notna() & applied_num.isna()
print(f"Applied: non-numeric (non-empty) = {int(bad_applied.sum())}")
if bad_applied.any():
    print(applied_str[bad_applied].value_counts().head(20).to_string())
print(f"Applied: missing = {int(applied_str.isna().sum())}")
print(f"Applied: negative = {int((applied_num < 0).sum())}")
print(f"Applied: zero = {int((applied_num == 0).sum())}")
print(f"Applied: non-integer = {int(((applied_num % 1) != 0).sum())}")
df["Applied"] = applied_num
print("Applied describe (numeric):")
print(df["Applied"].describe().to_string())

print("\nNull counts after typing:")
print(df.isna().sum().to_string())

# Year coverage
hdr("1b. YEAR COVERAGE")
print(f"Year range: {int(df['Year'].min())} - {int(df['Year'].max())}")
print(f"Distinct years: {df['Year'].nunique()}")
per_year = (
    df.groupby("Year")
    .agg(
        rows=("Applied", "size"),
        applied=("Applied", "sum"),
        asylum_countries=("Country of Asylum ISO", "nunique"),
        origin_countries=("Country of Origin ISO", "nunique"),
    )
    .reset_index()
)
per_year.to_csv(OUT / "01_data_quality_rows_per_year.csv", index=False)
print(per_year.to_string(index=False))
print(f"First year in file: {int(per_year['Year'].min())}")
print(f"Min rows/yr: {per_year['rows'].min()} in {int(per_year.loc[per_year['rows'].idxmin(), 'Year'])}")

# Distinct values for code columns
hdr("1c. CODE COLUMN VALUES")
code_tables = []
for c in CODE_COLS:
    vc = df[c].value_counts(dropna=False).rename_axis("value").reset_index(name="rows")
    vc["share_rows"] = (vc["rows"] / len(df)).round(4)
    vc["sum_applied"] = vc["value"].map(df.groupby(c)["Applied"].sum())
    vc.insert(0, "column", c)
    code_tables.append(vc)
    print(f"\n{c}: {df[c].nunique(dropna=False)} distinct")
    print(vc.drop(columns="column").to_string(index=False))
pd.concat(code_tables).to_csv(OUT / "01_data_quality_code_values.csv", index=False)

# Duplicates
hdr("1d. DUPLICATES")
full_dup = int(df.duplicated(keep=False).sum())
full_dup_extra = int(df.duplicated(keep="first").sum())
print(f"Exact full-row duplicates: rows involved={full_dup}, extra copies={full_dup_extra}")
key_all = KEY + CODE_COLS
key_dup = int(df.duplicated(subset=key_all, keep=False).sum())
key_dup_extra = int(df.duplicated(subset=key_all, keep="first").sum())
print(f"Duplicates on Year+asylum ISO+origin ISO+all code columns: rows involved={key_dup}, extra copies={key_dup_extra}")
print(f"  Applied in extra copies (full-row dup): {df.loc[df.duplicated(keep='first'), 'Applied'].sum()}")

# ISO and names
hdr("1e. ISO CODES AND NAMES")
for c in ISO_COLS:
    s = df[c]
    pattern_bad = ~s.str.fullmatch(r"[A-Z]{3}")
    suspect = s.isin(SUSPECT_ISO)
    print(f"\n{c}: distinct={s.nunique()}")
    print(f"  not matching ^[A-Z]{{3}}$: {int(pattern_bad.sum())} rows")
    print(f"  in suspect set {sorted(SUSPECT_ISO)}: {int(suspect.sum())} rows")
    odd = s[pattern_bad | suspect].value_counts()
    print(odd.to_string() if len(odd) else "  (none)")
for c in NAME_COLS + ISO_COLS + CODE_COLS:
    ws = raw[c].str.len() != raw[c].str.strip().str.len()
    dbl = raw[c].str.contains("  ", regex=False)
    print(f"Leading/trailing whitespace in {c}: {int(ws.sum())} rows; double spaces: {int(dbl.sum())}")
for c in NAME_COLS:
    print(f"Distinct {c}: {df[c].nunique()}")
# Name-to-ISO consistency
for name, iso in [("Country of Asylum", "Country of Asylum ISO"), ("Country of Origin", "Country of Origin ISO")]:
    n_names = df.groupby(iso)[name].nunique()
    n_iso = df.groupby(name)[iso].nunique()
    print(f"{name}: ISO codes with >1 name = {int((n_names > 1).sum())}; names with >1 ISO = {int((n_iso > 1).sum())}")

# ---------------------------------------------------------------- 2. double counting
hdr("2. DOUBLE COUNTING RISK")
total_applied = df["Applied"].sum()
print(f"Total Applied (all rows): {total_applied:,.0f}")
grp = df.groupby(KEY).size().rename("n_rows").reset_index()
multi_keys = grp[grp["n_rows"] > 1]
print(f"Year+asylum+origin groups: {len(grp)}; groups with >1 row: {len(multi_keys)}")
multi_rows = df.merge(multi_keys[KEY], on=KEY)
print(f"Rows inside multi-row groups: {len(multi_rows)} ({len(multi_rows)/len(df):.1%} of rows)")
print(f"Applied inside multi-row groups: {multi_rows['Applied'].sum():,.0f} "
      f"({multi_rows['Applied'].sum()/total_applied:.1%} of total)")

var_summary = {}
for c in ["Application type", "Decision level", "App_pc", "Procedure Type"]:
    nunique_per_group = df.groupby(KEY)[c].nunique()
    var_summary[c] = {
        "groups_with_>1_distinct_value": int((nunique_per_group > 1).sum()),
    }
    print(f"\nGroups (Year+asylum+origin) with >1 distinct '{c}': {int((nunique_per_group > 1).sum())}")
print("\nApplied by category value (all rows):")
cat_rows = []
for c in CODE_COLS:
    t = df.groupby(c)["Applied"].sum()
    for v, a in t.items():
        cat_rows.append({"column": c, "value": v, "applied": a, "share_of_total": a / total_applied})
    print(f"  {c}:")
    for v, a in t.sort_values(ascending=False).items():
        print(f"    {v:>6}: {a:>14,.0f}  ({a/total_applied:.1%})")
pd.DataFrame(cat_rows).to_csv(OUT / "02_double_count_applied_by_category.csv", index=False)

# Persons vs cases overlap in same group
pc = df.groupby(KEY)["App_pc"].agg(lambda s: tuple(sorted(set(s))))
both_pc = pc[pc.apply(len) > 1]
print(f"\nGroups containing BOTH App_pc=P and App_pc=C: {len(both_pc)}")
pc_both_applied = df[df.set_index(KEY).index.isin(both_pc.index)]["Applied"].sum()
print(f"Applied in those groups: {pc_both_applied:,.0f} ({pc_both_applied/total_applied:.1%} of total)")

# Application type x App_pc
cross = df.pivot_table(index="Application type", columns="App_pc", values="Applied", aggfunc="sum", fill_value=0)
cross.to_csv(OUT / "02_double_count_apptype_x_apppc.csv")
print("\nApplied: Application type x App_pc")
print(cross.to_string())

# Decision level x Application type
cross2 = df.pivot_table(index="Decision level", columns="Application type", values="Applied", aggfunc="sum", fill_value=0)
cross2.to_csv(OUT / "02_double_count_decision_x_apptype.csv")

dc_summary = pd.DataFrame(
    [
        {"metric": "total_applied", "value": total_applied},
        {"metric": "groups_year_asylum_origin", "value": len(grp)},
        {"metric": "groups_multi_row", "value": len(multi_keys)},
        {"metric": "rows_in_multi_row_groups", "value": len(multi_rows)},
        {"metric": "applied_in_multi_row_groups", "value": multi_rows["Applied"].sum()},
        {"metric": "groups_with_both_P_and_C", "value": len(both_pc)},
        {"metric": "applied_in_groups_with_both_P_and_C", "value": pc_both_applied},
    ]
)
dc_summary.to_csv(OUT / "02_double_count_summary.csv", index=False)

# ---------------------------------------------------------------- 3. aggregates
hdr("3. AGGREGATES")
yearly = df.groupby("Year")["Applied"].sum().reset_index()
yearly.to_csv(OUT / "03_total_applied_per_year.csv", index=False)
print(yearly.to_string(index=False))


def top_n(frame, col, n=20):
    t = frame.groupby(col)["Applied"].sum().sort_values(ascending=False).head(n)
    return t.rename("applied").reset_index()


periods = {
    "all_time": df,
    "2015_2019": df[df["Year"].between(2015, 2019)],
    "2020_latest": df[df["Year"] >= 2020],
}
for label, frame in periods.items():
    print(f"\n--- {label}: total Applied = {frame['Applied'].sum():,.0f}")
    o = top_n(frame, "Country of Origin")
    o.to_csv(OUT / f"03_top20_origin_{label}.csv", index=False)
    print("Top 20 origins:")
    print(o.to_string(index=False))
    a = top_n(frame, "Country of Asylum")
    a.to_csv(OUT / f"03_top20_asylum_{label}.csv", index=False)
    print("Top 20 asylum countries:")
    print(a.to_string(index=False))

corr = (
    df.groupby(["Country of Origin", "Country of Asylum", "Country of Origin ISO", "Country of Asylum ISO"])["Applied"]
    .sum()
    .sort_values(ascending=False)
    .head(20)
    .reset_index()
)
corr.to_csv(OUT / "03_top20_corridors_all_time.csv", index=False)
print("\nTop 20 corridors (all time):")
print(corr.to_string(index=False))

top10_origins = top_n(df, "Country of Origin", 10)["Country of Origin"].tolist()
matrix = (
    df[df["Country of Origin"].isin(top10_origins)]
    .pivot_table(index="Year", columns="Country of Origin", values="Applied", aggfunc="sum", fill_value=0)
    [top10_origins]
)
matrix.to_csv(OUT / "03_year_by_origin_top10.csv")
print("\nYear-by-origin matrix (top 10 origins), head/tail:")
print(matrix.head(3).to_string())
print(matrix.tail(3).to_string())

# ---------------------------------------------------------------- 4. figures
hdr("4. FIGURES")
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(yearly["Year"], yearly["Applied"], color="#1F6F8B")
ax.set_title("Total asylum applications (Applied) per year")
ax.set_xlabel("Year")
ax.set_ylabel("Applied")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
fig.tight_layout()
fig.savefig(FIG / "01_total_applications_per_year.png", dpi=150)
plt.close(fig)


def stacked(col, filename, title):
    top8 = top_n(df, col, 8)[col].tolist()
    pv = (
        df[df[col].isin(top8)]
        .pivot_table(index="Year", columns=col, values="Applied", aggfunc="sum", fill_value=0)
        .reindex(columns=top8, fill_value=0)
    )
    pv = pv.reindex(range(int(df["Year"].min()), int(df["Year"].max()) + 1), fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.stackplot(pv.index, [pv[c] for c in top8], labels=top8, alpha=0.9)
    ax.set_title(title)
    ax.set_xlabel("Year")
    ax.set_ylabel("Applied")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=150)
    plt.close(fig)
    print(f"{filename}: top 8 = {top8}")
    return pv


stacked("Country of Origin", "02_top8_origins_stacked.png",
        "Applications by country of origin, top 8 all-time origins (stacked)")
stacked("Country of Asylum", "03_top8_asylum_stacked.png",
        "Applications by country of asylum, top 8 all-time asylum countries (stacked)")

print("\nDone.")
