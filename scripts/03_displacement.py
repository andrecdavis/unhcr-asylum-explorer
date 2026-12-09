"""Displacement profiling: data quality, global totals, top lists, demographics, figures.

Reads the raw CSVs read-only. Writes to outputs/ and figures/.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("UNHCR_DATA_DIR", REPO.parent))  # folder holding the raw CSVs
ROOT = DATA
OUT = REPO / "outputs"
FIG = REPO / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

FD_PATH = ROOT / "forced_displacement_1951_2025_correct.csv"
DA_PATH = ROOT / "persons_of_concern_demographics.csv"
DO_PATH = ROOT / "persons_of_concern_demographics_origin.csv"

POP = [
    "Refugees",
    "Asylum-seekers",
    "IDPs",
    "Other people in need of international protection",
    "Stateless persons",
    "Host community",
    "Others of concern",
]
CORE = ["Refugees", "Asylum-seekers", "IDPs"]
UNK_ISO = {"UNK", "-"}
UNK_NAMES = {"unknown", "-"}
STATELESS_ISO = {"XXA"}
STATELESS_NAMES = {"stateless"}
COVER_MIN = 0.95  # a row has "good" coverage if Female Total + Male Total >= 95% of Total
SEX = ["Female", "Male"]
AGE = ["0 - 4", "5 - 11", "12 - 17", "18 - 59", "60+", "Other"]
CHILD = ["0 - 4", "5 - 11", "12 - 17"]


def hdr(text):
    print(f"\n===== {text} =====")


def save(df, name):
    path = OUT / name
    df.to_csv(path, index=False)
    print(f"wrote {Path(path).relative_to(REPO)}")


# ----------------------------------------------------------------------------
# (a) forced displacement stocks
# ----------------------------------------------------------------------------
fd = pd.read_csv(FD_PATH)

hdr("A1 dtypes")
print(fd.dtypes.to_string())

hdr("A1 nulls per column")
print(fd.isna().sum().to_string())

hdr("A1 year range and rows")
print(f"year min={fd.Year.min()} max={fd.Year.max()} distinct_years={fd.Year.nunique()} rows={len(fd)}")
rows_py = fd.groupby("Year").size().rename("rows").reset_index()
save(rows_py, "03_rows_per_year_forced_displacement.csv")
print(rows_py.describe().loc[["min", "max", "mean"]].to_string())
print("last 5 years:", rows_py.tail(5).to_dict("records"))

hdr("A1 trailing/leading whitespace in text columns")
for c in fd.select_dtypes("object").columns:
    s = fd[c].astype(str)
    mask = s != s.str.strip()
    if mask.any():
        raw = sorted({repr(v) for v in s[mask]})
        print(f"{c}: {int(mask.sum())} rows affected; distinct raw values: {raw[:10]}")
    else:
        print(f"{c}: none")

hdr("A1 negative values")
print((fd[POP] < 0).sum().to_string())

hdr("A1 duplicate keys")
print("duplicate (Year, Asylum ISO, Origin ISO):", int(fd.duplicated(["Year", "Country of Asylum ISO", "Country of Origin ISO"]).sum()))
print("duplicate (Year, Asylum name, Origin name):", int(fd.duplicated(["Year", "Country of Asylum", "Country of Origin"]).sum()))
print("fully duplicated rows:", int(fd.duplicated().sum()))

hdr("A1 unknown-origin share by decade")
origin_iso = fd["Country of Origin ISO"].astype(str).str.strip()
origin_name = fd["Country of Origin"].astype(str).str.strip().str.lower()
m_unk = origin_iso.isin(UNK_ISO) | origin_name.isin(UNK_NAMES)
m_sl = origin_iso.isin(STATELESS_ISO) | origin_name.isin(STATELESS_NAMES)
print(f"rows with unknown origin: {int(m_unk.sum())}; rows with stateless origin: {int(m_sl.sum())}")
work = fd.assign(decade=(fd.Year // 10 * 10).astype(str) + "s", m_unk=m_unk, m_sl=m_sl)
dq_rows = []
for dec, g in work.groupby("decade"):
    for p in POP:
        tot = g[p].sum()
        def share(mask):
            return float(g.loc[mask, p].sum() / tot) if tot > 0 else np.nan
        dq_rows.append({
            "decade": dec,
            "population": p,
            "total": int(tot),
            "share_unknown_origin": share(g.m_unk),
            "share_stateless_origin": share(g.m_sl),
            "share_either": share(g.m_unk | g.m_sl),
        })
dq_dec = pd.DataFrame(dq_rows)
save(dq_dec, "03_unknown_origin_share_by_decade.csv")
piv = dq_dec.pivot(index="decade", columns="population", values="share_either").round(4)
print("share_either (unknown or stateless origin) by decade:")
print(piv.to_string())

hdr("A1 latest year vs prior year (partial-year check)")
latest = int(fd.Year.max())
prev = latest - 1
tot_py = fd.groupby("Year")[POP].sum()
rows_ratio = (fd.Year == latest).sum() / (fd.Year == prev).sum()
core_ratio = tot_py.loc[latest, CORE].sum() / tot_py.loc[prev, CORE].sum()
print(f"row ratio {latest}/{prev} = {rows_ratio:.4f}")
print(f"Refugees+Asylum-seekers+IDPs ratio {latest}/{prev} = {core_ratio:.4f}")
print("per-column ratio:")
print((tot_py.loc[latest] / tot_py.loc[prev]).round(4).to_string())
complete = rows_ratio >= 0.95 and core_ratio >= 0.90
latest_complete = latest if complete else prev
print(f"rule: complete if row ratio >= 0.95 and core ratio >= 0.90 -> complete={complete}")
print(f"latest complete year used for top lists: {latest_complete}")

# ----------------------------------------------------------------------------
# (2) global totals and first non-zero years
# ----------------------------------------------------------------------------
hdr("A2 global totals per year")
tot = fd.groupby("Year")[POP].sum().reset_index()
save(tot, "03_global_totals_by_year.csv")
print(tot.tail(3).to_string(index=False))

hdr("A2 first year each population column is non-zero")
first_rows = []
for p in POP:
    nz = tot.loc[tot[p] > 0, "Year"]
    first = int(nz.min()) if len(nz) else None
    zeros_after = int((tot.loc[tot.Year >= first, p] == 0).sum()) if first else None
    first_rows.append({
        "population": p,
        "first_nonzero_year": first,
        "value_in_first_year": int(tot.loc[tot.Year == first, p].iloc[0]) if first else None,
        "years_with_zero_since_first": zeros_after,
    })
first_df = pd.DataFrame(first_rows)
save(first_df, "03_first_nonzero_year_by_population.csv")
print(first_df.to_string(index=False))

# ----------------------------------------------------------------------------
# (3) top-15 lists
# ----------------------------------------------------------------------------
def top_n(df, group_col, year, value, n=15):
    s = df[df.Year == year].groupby(group_col)[value].sum().sort_values(ascending=False).head(n)
    return pd.DataFrame({
        "year": year,
        "rank": range(1, len(s) + 1),
        "country": s.index,
        value.lower().replace(" ", "_"): s.values.astype(int),
    })


TOP_YEARS = sorted({latest_complete, 2000, 2010})

hdr("A3 top 15 refugee origins")
orig_top = pd.concat([top_n(fd, "Country of Origin", y, "Refugees") for y in TOP_YEARS], ignore_index=True)
save(orig_top, "03_top15_refugee_origins.csv")
for y in TOP_YEARS:
    print(f"-- {y}")
    print(orig_top[orig_top.year == y].to_string(index=False))

hdr("A3 top 15 refugee asylum/host countries")
host_top = pd.concat([top_n(fd, "Country of Asylum", y, "Refugees") for y in TOP_YEARS], ignore_index=True)
save(host_top, "03_top15_refugee_hosts.csv")
for y in TOP_YEARS:
    print(f"-- {y}")
    print(host_top[host_top.year == y].to_string(index=False))

hdr(f"A3 top 15 countries by IDPs, {latest_complete} (grouped by Country of Asylum)")
idp_top = top_n(fd, "Country of Asylum", latest_complete, "IDPs")
save(idp_top, "03_top15_idps_by_country.csv")
print(idp_top.to_string(index=False))

# ----------------------------------------------------------------------------
# (b) demographics
# ----------------------------------------------------------------------------
def demo_profile(path, basis):
    d = pd.read_csv(path)
    country_col = "Country of Asylum" if basis == "asylum" else "Country of Origin"
    fm = d["Female Total"] + d["Male Total"]
    bucket_cols = [f"{s} {a}" for s in SEX for a in AGE]
    bucket_sum = d[bucket_cols].sum(axis=1)
    mismatch = int(((bucket_sum - fm).abs() > 0).sum())
    d = d.assign(fm=fm)
    d["good"] = (d["Total"] > 0) & (d["fm"] >= COVER_MIN * d["Total"])

    hdr(f"B {basis} file: {path.name}")
    print(f"year range {d.Year.min()}-{d.Year.max()}, rows {len(d)}")
    print(f"rows where age buckets (incl. Other) != Female Total + Male Total: {mismatch}")
    print(f"rows with '-' in {country_col}: {int((d[country_col] == '-').sum())}")

    recs = []
    for y, g in d.groupby("Year"):
        gg = g[g.good]
        fm_good = gg["fm"].sum()
        child = sum(gg[f"{s} {a}"].sum() for s in SEX for a in CHILD)
        sixty = sum(gg[f"{s} 60+"].sum() for s in SEX)
        tot_all = g["Total"].sum()
        recs.append({
            "basis": basis,
            "year": int(y),
            "rows": len(g),
            "countries": int(g.loc[g[country_col] != "-", country_col].nunique()),
            "total_sum": int(tot_all),
            "coverage_share_all_rows": float(g["fm"].sum() / tot_all) if tot_all > 0 else np.nan,
            "other_bucket_share_of_total": float((g["Female Other"] + g["Male Other"]).sum() / tot_all) if tot_all > 0 else np.nan,
            "good_coverage_rows": len(gg),
            "good_coverage_fm_sum": int(fm_good),
            "child_0_17_share": float(child / fm_good) if fm_good > 0 else np.nan,
            "women_girls_share": float(gg["Female Total"].sum() / fm_good) if fm_good > 0 else np.nan,
            "age_60plus_share": float(sixty / fm_good) if fm_good > 0 else np.nan,
        })
    out = pd.DataFrame(recs)
    print(out.round(4).to_string(index=False))
    return out


demo_asy = demo_profile(DA_PATH, "asylum")
demo_org = demo_profile(DO_PATH, "origin")
demo = pd.concat([demo_asy, demo_org], ignore_index=True)
save(demo, "03_demographics_profile_by_year.csv")

# ----------------------------------------------------------------------------
# (5) figures
# ----------------------------------------------------------------------------
hdr("Figures")
# 1. global stacked area
fig, ax = plt.subplots(figsize=(11, 6))
ax.stackplot(tot.Year, [tot[p] / 1e6 for p in POP], labels=POP, alpha=0.9)
ax.set_title("Forced displacement by population type, end-of-year stocks, 1951-2025")
ax.set_xlabel("Year")
ax.set_ylabel("Persons (millions)")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
p1 = FIG / "03_global_population_types_stacked.png"
fig.savefig(p1, dpi=150)
plt.close(fig)
print(f"wrote {Path(p1).relative_to(REPO)}")

# 2. top-10 refugee origins over time
top10 = fd[fd.Year == latest_complete].groupby("Country of Origin")["Refugees"].sum().nlargest(10).index.tolist()
wide = (fd[fd["Country of Origin"].isin(top10)]
        .groupby(["Year", "Country of Origin"])["Refugees"].sum()
        .unstack(fill_value=0)
        .reindex(columns=top10)
        .reset_index())
save(wide, "03_top10_refugee_origins_over_time.csv")
fig, ax = plt.subplots(figsize=(11, 6))
for c in top10:
    ax.plot(wide.Year, wide[c] / 1e6, label=c, linewidth=1.6)
ax.set_title(f"Top 10 refugee origins (ranked {latest_complete}) over time")
ax.set_xlabel("Year")
ax.set_ylabel("Refugees (millions)")
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
p2 = FIG / "03_top10_refugee_origins_over_time.png"
fig.savefig(p2, dpi=150)
plt.close(fig)
print(f"wrote {Path(p2).relative_to(REPO)}")

# 3. children share per year from demographics
fig, ax = plt.subplots(figsize=(9, 5))
for label, sub, style in [("asylum file", demo_asy, "o-"), ("origin file", demo_org, "s--")]:
    ax.plot(sub.year, sub.child_0_17_share * 100, style, label=label)
ax.set_title("Children (0-17) share of persons with age/sex breakdown (good-coverage rows)")
ax.set_xlabel("Year")
ax.set_ylabel("Share of persons (%)")
ax.set_ylim(0, None)
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
p3 = FIG / "03_children_share_by_year.png"
fig.savefig(p3, dpi=150)
plt.close(fig)
print(f"wrote {Path(p3).relative_to(REPO)}")

hdr("Headline numbers")
hl = tot[tot.Year == latest_complete][POP].iloc[0]
print(f"latest complete year {latest_complete} global totals:")
print(hl.astype(int).to_string())
print(f"latest refugee origin: {orig_top[orig_top.year == latest_complete].iloc[0]['country']} "
      f"{int(orig_top[orig_top.year == latest_complete].iloc[0]['refugees'])}")
