"""
04_conflict.py
UCDP GED (v25.1) and UCDP/PRIO conflict-year profiling, country-year table with
ISO alpha-3 codes, top-N tables, and a global deaths-by-violence-type figure.

Writes to outputs/ and figures/.
"""
import re
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("UNHCR_DATA_DIR", REPO.parent))  # folder holding the raw CSVs
BASE = DATA
OUT = REPO / "outputs"
FIG = REPO / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

VIOLENCE_LABELS = {1: "state-based", 2: "non-state", 3: "one-sided"}


def hdr(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# ---------------------------------------------------------------------------
# (a) GED event dataset
# ---------------------------------------------------------------------------
GED_COLS = ["id", "year", "type_of_violence", "country", "country_id", "region",
            "best", "high", "low", "deaths_civilians"]
ged = pd.read_csv(BASE / "GEDEvent_v25_1.csv", usecols=GED_COLS)

hdr("(a) GED profile")
print("rows:", len(ged), "| columns loaded:", ged.columns.tolist())
print("year range:", ged["year"].min(), "-", ged["year"].max())
print("negative best values:", int((ged["best"] < 0).sum()),
      "| missing best:", int(ged["best"].isna().sum()))
print("distinct countries:", ged["country"].nunique(),
      "| distinct country_id:", ged["country_id"].nunique())

type_tot = (ged.groupby("type_of_violence")
            .agg(events=("id", "size"), deaths_best=("best", "sum"))
            .reset_index())
type_tot["label"] = type_tot["type_of_violence"].map(VIOLENCE_LABELS)
print("\nTotals by type_of_violence:")
print(type_tot.to_string(index=False))

events_year = ged.groupby("year").size().rename("n_events")
deaths_year = (ged.groupby("year")[["best", "high", "low", "deaths_civilians"]]
               .sum()
               .rename(columns={"best": "deaths_best", "high": "deaths_high",
                                "low": "deaths_low"}))
by_type_deaths = ged.pivot_table(index="year", columns="type_of_violence",
                                 values="best", aggfunc="sum", fill_value=0)
by_type_deaths.columns = [f"deaths_best_type{int(c)}" for c in by_type_deaths.columns]
by_type_events = ged.pivot_table(index="year", columns="type_of_violence",
                                 values="id", aggfunc="count", fill_value=0)
by_type_events.columns = [f"n_events_type{int(c)}" for c in by_type_events.columns]

year_profile = pd.concat([events_year, deaths_year, by_type_events, by_type_deaths],
                         axis=1).reset_index()
year_profile.to_csv(OUT / "ged_profile_by_year.csv", index=False)
print("\nEvents and deaths per year:")
print(year_profile.to_string(index=False))

# Outliers in yearly death totals (Tukey fences on deaths_best)
q1, q3 = deaths_year["deaths_best"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
print(f"\nYearly deaths_best: median={deaths_year['deaths_best'].median():,.0f}, "
      f"Q1={q1:,.0f}, Q3={q3:,.0f}, Tukey upper fence={upper:,.0f}")
outlier_years = deaths_year.index[deaths_year["deaths_best"] > upper].tolist()
print("Outlier years (above upper fence):", outlier_years)
top_death_years = deaths_year["deaths_best"].sort_values(ascending=False).head(5).index
for y in sorted(set(outlier_years) | set(top_death_years)):
    drv = (ged[ged["year"] == y].groupby("country")["best"].sum()
           .sort_values(ascending=False).head(3))
    share = drv.iloc[0] / deaths_year.loc[y, "deaths_best"] if deaths_year.loc[y, "deaths_best"] else float("nan")
    print(f"  {y}: total deaths_best={deaths_year.loc[y, 'deaths_best']:,.0f}; "
          f"top drivers: " + "; ".join(f"{c} {v:,.0f}" for c, v in drv.items())
          + f" (top share {share:.1%})")

# ---------------------------------------------------------------------------
# (c) Verify gnwo_to_iso_codes.csv contents
# ---------------------------------------------------------------------------
hdr("(c) gnwo_to_iso_codes.csv verification")
# keep_default_na=False so "NA" (Namibia alpha-2) is not read as missing
iso = pd.read_csv(BASE / "gnwo_to_iso_codes.csv", keep_default_na=False, dtype=str)
print("shape:", iso.shape)
print("columns:", iso.columns.tolist())
print("contains any Gleditsch-Ward column (gwno/gw/cow):",
      any(re.search(r"gw|gwno|cow", c, re.I) for c in iso.columns))
print("alpha-3 unique:", iso["alpha-3"].is_unique, "| all 3 letters:",
      iso["alpha-3"].str.fullmatch(r"[A-Z]{3}").all())
print("country-code all 3 digits:", iso["country-code"].str.fullmatch(r"\d{3}").all())
print("sample rows:")
print(iso[["name", "alpha-2", "alpha-3", "country-code"]].head(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 2. Country-year table with ISO alpha-3
# ---------------------------------------------------------------------------
hdr("2. Country-year table")
cy = (ged.groupby(["country", "country_id", "year"], as_index=False)
      .agg(n_events=("id", "size"),
           deaths_best=("best", "sum"),
           deaths_low=("low", "sum"),
           deaths_high=("high", "sum"),
           deaths_civilians=("deaths_civilians", "sum")))
print("country-year rows:", len(cy))

name_to_a3 = {n.strip().casefold(): a for n, a in zip(iso["name"], iso["alpha-3"])}

# Manual fixes: GED name -> ISO alpha-3. Keys are exact GED names.
MANUAL = {
    "Russia (Soviet Union)": "RUS",
    "DR Congo (Zaire)": "COD",
    "Myanmar (Burma)": "MMR",
    "Yemen (North Yemen)": "YEM",
    "Serbia (Yugoslavia)": "SRB",
    "Bosnia-Herzegovina": "BIH",
    "Syria": "SYR",
    "Iran": "IRN",
    "Venezuela": "VEN",
    "Tanzania": "TZA",
    "Ivory Coast": "CIV",
    "Cambodia (Kampuchea)": "KHM",
    "Zimbabwe (Rhodesia)": "ZWE",
    "Madagascar (Malagasy)": "MDG",
    "Kingdom of eSwatini (Swaziland)": "SWZ",
    "North Macedonia": "MKD",
    "Moldova": "MDA",
    "Bolivia": "BOL",
    "Laos": "LAO",
    "South Korea": "KOR",
    "North Korea": "PRK",
    "Turkey": "TUR",
    "United States of America": "USA",
    "United Kingdom": "GBR",
    "Vietnam (North Vietnam)": "VNM",
    "Vietnam": "VNM",
    "Cape Verde": "CPV",
    "Kosovo": "XKX",          # not in ISO 3166; user-assigned code
    "Ethiopia (Eritrea)": "ETH",
    "Sudan (North Sudan)": "SDN",
    "Germany (West Germany)": "DEU",
    "Pakistan (East Pakistan)": "PAK",
    "Congo": "COG",
    "Netherlands": "NLD",     # ISO name is "Netherlands, Kingdom of the"
}


def to_iso3(name):
    if name in MANUAL:
        return MANUAL[name], "manual"
    key = name.strip().casefold()
    if key in name_to_a3:
        return name_to_a3[key], "exact"
    base = re.sub(r"\s*\(.*?\)\s*", " ", name).strip().casefold()
    if base in name_to_a3:
        return name_to_a3[base], "stripped_parenthetical"
    return None, "unmatched"


mapping = {}
for c in sorted(cy["country"].unique()):
    mapping[c] = to_iso3(c)

fallback_used = {c: v for c, v in mapping.items() if v[1] == "stripped_parenthetical"}
print("\nMatched via manual dictionary:", sum(v[1] == "manual" for v in mapping.values()))
print("Matched exactly:", sum(v[1] == "exact" for v in mapping.values()))
print("Matched via parenthetical-stripping fallback (review):")
for c, (code, _) in fallback_used.items():
    print(f"   {c!r} -> {code}")

unmatched = [c for c, v in mapping.items() if v[1] == "unmatched"]
print("\nUNMATCHED GED countries:", len(unmatched))
for c in unmatched:
    print("   ", repr(c))

cy["iso3"] = cy["country"].map(lambda c: mapping[c][0])
cy.to_csv(OUT / "conflict_country_year.csv", index=False)
print("\nSaved conflict_country_year.csv; rows with no iso3:", int(cy["iso3"].isna().sum()))

# Sanity check: GW code vs ISO numeric (they are different code systems)
ged_ids = ged[["country", "country_id"]].drop_duplicates()
iso_num = dict(zip(iso["name"].str.strip().str.casefold(), iso["country-code"]))
cmp_rows = []
for _, r in ged_ids.iterrows():
    code = mapping.get(r["country"], (None, None))[0]
    if code is None:
        continue
    iso_num_code = iso.loc[iso["alpha-3"] == code, "country-code"]
    if len(iso_num_code):
        cmp_rows.append((r["country"], int(r["country_id"]), int(iso_num_code.iloc[0])))
cmp_df = pd.DataFrame(cmp_rows, columns=["country", "gw_country_id", "iso_numeric"])
print(f"\nGW country_id equal to ISO numeric for {int((cmp_df.gw_country_id == cmp_df.iso_numeric).sum())} "
      f"of {len(cmp_df)} matched countries")
print(cmp_df.head(8).to_string(index=False))

# ---------------------------------------------------------------------------
# 3. Top 20 country-years and top 15 countries by period
# ---------------------------------------------------------------------------
hdr("3. Top tables")
top20 = cy.nlargest(20, "deaths_best")[["country", "country_id", "iso3", "year",
                                         "n_events", "deaths_best", "deaths_low",
                                         "deaths_high", "deaths_civilians"]]
top20.to_csv(OUT / "top20_country_years_deaths_best.csv", index=False)
print(top20.to_string(index=False))

latest = int(ged["year"].max())
for start in (1989, 2015):
    sub = cy[(cy["year"] >= start) & (cy["year"] <= latest)]
    top = (sub.groupby(["country", "iso3"], dropna=False, as_index=False)
           .agg(deaths_best=("deaths_best", "sum"), n_events=("n_events", "sum"))
           .nlargest(15, "deaths_best"))
    fn = OUT / f"top15_countries_{start}_{latest}.csv"
    top.to_csv(fn, index=False)
    print(f"\nTop 15 countries, {start}-{latest}  (saved {fn.name})")
    print(top.to_string(index=False))

# Syria coverage check (for caveats)
syr = cy[cy["iso3"] == "SYR"].set_index("year")[["n_events", "deaths_best"]]
if len(syr):
    print("\nSyria by year (2011-2014):")
    print(syr.loc[2011:2014].to_string())
    print("Syria first year in GED:", int(syr.index.min()))

# ---------------------------------------------------------------------------
# 4. UCDP/PRIO conflict-year dataset
# ---------------------------------------------------------------------------
hdr("4. UCDP/PRIO conflict-year profile")
pc = pd.read_csv(BASE / "UcdpPrioConflict_v25_1.csv")
print("rows:", len(pc), "| columns:", pc.columns.tolist())
print("year range:", pc["year"].min(), "-", pc["year"].max())
per_year = (pc.groupby("year")
            .agg(conflict_year_rows=("conflict_id", "size"),
                 distinct_conflicts=("conflict_id", "nunique"))
            .reset_index())
per_year.to_csv(OUT / "ucdp_prio_conflicts_by_year.csv", index=False)
print("conflict-year rows per year (first 5 / last 5):")
print(pd.concat([per_year.head(5), per_year.tail(5)]).to_string(index=False))
print("\nBy intensity_level (1 = minor 25-999 deaths/yr, 2 = war >=1000 per UCDP codebook):")
print(pc["intensity_level"].value_counts().sort_index().to_string())
print("\nBy type_of_conflict (1 extrasystemic, 2 interstate, 3 intrastate, 4 internationalized intrastate):")
print(pc["type_of_conflict"].value_counts().sort_index().to_string())

# ---------------------------------------------------------------------------
# 5. Figure: global deaths per year stacked by type of violence
# ---------------------------------------------------------------------------
hdr("5. Figure")
years = by_type_deaths.index.values
fig, ax = plt.subplots(figsize=(11, 6))
bottom = pd.Series(0.0, index=by_type_deaths.index)
colors = {"deaths_best_type1": "#1f4e79", "deaths_best_type2": "#e08e2b",
          "deaths_best_type3": "#7a9e3c"}
for col in ["deaths_best_type1", "deaths_best_type2", "deaths_best_type3"]:
    if col not in by_type_deaths.columns:
        continue
    t = int(col[-1])
    ax.bar(years, by_type_deaths[col], bottom=bottom, color=colors[col],
           label=f"{VIOLENCE_LABELS[t]} (type {t})", width=0.8)
    bottom = bottom + by_type_deaths[col]
ax.set_title("Global deaths per year by type of violence (UCDP GED v25.1, best estimate)")
ax.set_xlabel("Year")
ax.set_ylabel("Deaths (best estimate)")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.01, "Source: UCDP Georeferenced Event Dataset v25.1", fontsize=8, color="grey")
fig.tight_layout()
fig_path = FIG / "global_deaths_by_violence_type.png"
fig.savefig(fig_path, dpi=150)
print("saved", Path(fig_path).relative_to(REPO))

hdr("Done")
print("outputs:", sorted(p.name for p in OUT.iterdir()))
