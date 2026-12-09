"""Cross-dataset analysis: headline totals, new vs all applications, decision rates,
destination grant rates vs origin mix (leave-one-out), conflict vs new applications,
out-of-time forecast comparison, stocks vs flows, 2025 coverage."""
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
import os
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("UNHCR_DATA_DIR", REPO.parent))  # folder holding the raw CSVs
os.chdir(DATA)
OUT = str(REPO / "outputs") + "/"


def load(path):
    df = pd.read_csv(path, keep_default_na=False)  # "NA" is a real code
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    for c in df.select_dtypes("object"):
        df[c] = df[c].str.strip()
    return df


app = load("asylum_applications_1951_2025.csv")
dec = load("asylum_decisions_1951_2025.csv")
fd = load("forced_displacement_1951_2025_correct.csv")
con = pd.read_csv(OUT + "conflict_country_year.csv")

print("=== A. HEADLINE TOTALS ===")
print("apps rows", len(app), "total applied", app.applied.sum(), "years", app.year.min(), app.year.max())
print("apps by year (tail):\n", app.groupby("year").applied.sum().tail(6))
print("apps by application_type:\n", app.groupby("application_type").applied.sum().sort_values(ascending=False))
print("apps by decision_level:\n", app.groupby("decision_level").applied.sum().sort_values(ascending=False))
print("dec rows", len(dec), "dec_total", dec.dec_total.sum())
print("dec_level codes (NA is a code, not null):\n", dec.groupby("dec_level").dec_total.sum().sort_values(ascending=False))
print("conflict rows", len(con), "deaths", con.deaths_best.sum(), "years", con.year.min(), con.year.max())
print("top conflict country-years:\n", con.nlargest(5, "deaths_best")[["country", "iso3", "year", "deaths_best"]])

print("\n=== B. HOW MUCH DOES FILTERING CHANGE THE HEADLINES? ===")
new = app[app.application_type == "N"]
yr = pd.DataFrame({
    "all_rows": app.groupby("year").applied.sum(),
    "new_only": new.groupby("year").applied.sum(),
    "new_persons": new[new.app_pc == "P"].groupby("year").applied.sum(),
})
yr["new_share"] = (yr.new_only / yr.all_rows).round(3)
print(yr)
yr.to_csv(OUT + "05_applications_all_vs_new_by_year.csv")
for label, d in [("all rows", app), ("new only", new)]:
    print(f"top 8 origins ({label}):", d.groupby("country_of_origin").applied.sum().nlargest(8).to_dict())
    print(f"top 8 asylum ({label}):", d.groupby("country_of_asylum").applied.sum().nlargest(8).to_dict())


def rates(d):
    s = d[["dec_recognized", "dec_other", "dec_rejected", "dec_closed", "dec_total"]].sum()
    sub = s.dec_recognized + s.dec_other + s.dec_rejected
    return pd.Series({
        "substantive": sub,
        "recog_rate": s.dec_recognized / sub,
        "protect_rate": (s.dec_recognized + s.dec_other) / sub,
        "naive_recog_over_total": s.dec_recognized / s.dec_total,
        "closed_share": s.dec_closed / s.dec_total,
    })


print("\nDecision rates, pooled vs by level:")
r = pd.concat({"ALL": rates(dec), **{k: rates(g) for k, g in dec.groupby("dec_level") if g.dec_total.sum() > 500_000}}, axis=1).T
print(r.round(3))
r.to_csv(OUT + "05_decision_rates_by_level.csv")

fi = dec[(dec.dec_level == "FI") & (dec.year >= 2015)]
print("\nFirst-instance only, 2015+: protection rate by asylum country (top 15 by volume)")
g = fi.groupby("country_of_asylum").apply(rates, include_groups=False)
print(g.nlargest(15, "substantive").round(3))
print("\nAfghans, 2015+, protection rate by asylum country: pooled vs first-instance")
for lab, d in [("pooled", dec[dec.year >= 2015]), ("FI", fi)]:
    a = d[d.country_of_origin_iso == "AFG"].groupby("country_of_asylum").apply(rates, include_groups=False)
    print(lab, "\n", a.nlargest(8, "substantive")[["substantive", "protect_rate", "closed_share"]].round(3))
print("\nAfghans in USA by year (FI+pooled all levels):")
u = dec[(dec.country_of_origin_iso == "AFG") & (dec.country_of_asylum_iso == "USA")]
print(u.groupby(["year"])[["dec_recognized", "dec_other", "dec_rejected", "dec_closed"]].sum().tail(8))

# composition effect: global protection rate if origin mix were held fixed
print("\nOrigin-mix effect on asylum-country protection rates (2015+, all levels, leave-one-country-out):")
d15 = dec[dec.year >= 2015].copy()
d15["sub"] = d15.dec_recognized + d15.dec_other + d15.dec_rejected
d15["pos"] = d15.dec_recognized + d15.dec_other
# Expected rate for a destination = each origin's protection rate in all OTHER destinations
# (leave-one-country-out), weighted by the destination's own origin mix.
o = d15.groupby("country_of_origin_iso")[["pos", "sub"]].sum().add_prefix("o_")
co = d15.groupby(["country_of_asylum", "country_of_origin_iso"])[["pos", "sub"]].sum().reset_index()
co = co.join(o, on="country_of_origin_iso")
co["rate_loo"] = (co.o_pos - co.pos) / (co.o_sub - co["sub"]).replace(0, np.nan)
co = co.dropna(subset=["rate_loo"])
co["expected_pos"] = co["sub"] * co.rate_loo
c = co.groupby("country_of_asylum")[["pos", "expected_pos", "sub"]].sum()
c = c[c["sub"] >= 100_000]
c["actual"] = c.pos / c["sub"]
c["expected_from_origin_mix"] = c.expected_pos / c["sub"]
c["gap"] = c.actual - c.expected_from_origin_mix
print(c[["sub", "actual", "expected_from_origin_mix", "gap"]].sort_values("gap").round(3))
c.to_csv(OUT + "05_asylum_country_actual_vs_expected.csv")
print("corr(actual, expected) across these countries:", round(c.actual.corr(c.expected_from_origin_mix), 3))

print("\n=== C. CONFLICT vs NEW APPLICATIONS (origin-year, 2006-2024; type N only comparable from 2006) ===")
oy = (new[(new.year >= 2006) & (new.year <= 2024) & ~new.country_of_origin_iso.isin(["UNK", "XXA"])]
      .groupby(["country_of_origin_iso", "year"]).applied.sum().rename("apps").reset_index()
      .rename(columns={"country_of_origin_iso": "iso3"}))
idx = pd.MultiIndex.from_product([oy.iso3.unique(), range(2006, 2025)], names=["iso3", "year"])
p = oy.set_index(["iso3", "year"]).reindex(idx, fill_value=0).reset_index()
cd = con.groupby(["iso3", "year"]).deaths_best.sum().reset_index()
p = p.merge(cd, on=["iso3", "year"], how="left").fillna({"deaths_best": 0})
p = p.sort_values(["iso3", "year"])
p["la"], p["ld"] = np.log1p(p.apps), np.log1p(p.deaths_best)
for k in (1, 2):
    p[f"la_lag{k}"] = p.groupby("iso3").la.shift(k)
    p[f"ld_lag{k}"] = p.groupby("iso3").ld.shift(k)
p["dla"] = p.la - p.la_lag1
p["dld"] = p.ld - p.ld_lag1

tot = p.apps.sum()
ever = p.groupby("iso3").deaths_best.sum()
print("origins:", p.iso3.nunique(), "| origins with any GED deaths 2000-24:", (ever > 0).sum())
print("share of new apps from origin-years with 0 deaths that year:", round(p[p.deaths_best == 0].apps.sum() / tot, 3))
print("share from origin-years with <25 deaths:", round(p[p.deaths_best < 25].apps.sum() / tot, 3))
print("share from origin-years with >=1000 deaths:", round(p[p.deaths_best >= 1000].apps.sum() / tot, 3))
print("share from origins with <1000 deaths over whole period:", round(p[p.iso3.map(ever) < 1000].apps.sum() / tot, 3))
big = p.groupby("iso3").agg(apps=("apps", "sum"), deaths=("deaths_best", "sum")).nlargest(20, "apps")
print("top 20 origins (new apps) with total GED deaths 2000-24:\n", big)
big.to_csv(OUT + "05_top_origins_apps_vs_deaths.csv")

q = p.dropna()
print("\nSpearman levels (pooled country-years):", round(q.apps.corr(q.deaths_best, method="spearman"), 3))
w = q.copy()
for v in ("la", "ld", "ld_lag1"):
    w[v + "_w"] = w[v] - w.groupby("iso3")[v].transform("mean") - w.groupby("year")[v].transform("mean") + w[v].mean()
print("Within-country (two-way demeaned) corr log apps vs log deaths same year:", round(w.la_w.corr(w.ld_w), 3),
      "| vs deaths lag1:", round(w.la_w.corr(w.ld_lag1_w), 3))
print("Corr of year-on-year changes: dlog apps vs dlog deaths same year:", round(q.dla.corr(q.dld), 3))
q2 = q.assign(dld_lag=q.groupby("iso3").dld.shift(1)).dropna()
print("  ... vs dlog deaths previous year:", round(q2.dla.corr(q2.dld_lag), 3))


def ols(train, test, cols, y="la"):
    X = np.column_stack([np.ones(len(train))] + [train[c] for c in cols])
    b = np.linalg.lstsq(X, train[y], rcond=None)[0]
    Xt = np.column_stack([np.ones(len(test))] + [test[c] for c in cols])
    return Xt @ b, b


tr, te = q[q.year <= 2019], q[q.year >= 2020]
print(f"\nOut-of-time test: train 2008-2019 (n={len(tr)}), test 2020-2024 (n={len(te)}); target log1p(new apps)")
res = {}
res["random walk (apps_t-1)"] = te.la_lag1.values
for name, cols in {
    "AR: app lags 1-2": ["la_lag1", "la_lag2"],
    "conflict only: deaths t, t-1, t-2": ["ld", "ld_lag1", "ld_lag2"],
    "AR + lagged deaths (t-1,t-2) [forecastable]": ["la_lag1", "la_lag2", "ld_lag1", "ld_lag2"],
    "AR + same-year deaths [not a forecast]": ["la_lag1", "la_lag2", "ld", "ld_lag1"],
}.items():
    res[name], b = ols(tr, te, cols)
    print(f"  coefs {name}: {np.round(b, 3)}")
rows = []
for name, pred in res.items():
    e = te.la.values - pred
    raw = np.abs(te.apps.values - np.expm1(pred))
    rows.append({"model": name, "MAE_log": np.abs(e).mean(), "RMSE_log": np.sqrt((e ** 2).mean()),
                 "R2_log": 1 - (e ** 2).sum() / ((te.la - te.la.mean()) ** 2).sum(), "MAE_persons": raw.mean()})
m = pd.DataFrame(rows).set_index("model").round(3)
print(m)
m.to_csv(OUT + "05_forecast_comparison.csv")

# sensitivity: drop the few giant country-years
print("\nSensitivity: within corr excluding SYR, UKR, AFG, ETH, RWA:")
w2 = w[~w.iso3.isin(["SYR", "UKR", "AFG", "ETH", "RWA"])]
print(" same-year:", round(w2.la_w.corr(w2.ld_w), 3))
print("Conflict onsets: origin-years where deaths go from <100 to >=1000 (n, median app ratio t/t-1, t+1/t-1):")
p["d_prev"] = p.groupby("iso3").deaths_best.shift(1)
p["a_prev"] = p.groupby("iso3").apps.shift(1)
p["a_next"] = p.groupby("iso3").apps.shift(-1)
on = p[(p.d_prev < 100) & (p.deaths_best >= 1000) & (p.a_prev >= 100)]
print(len(on), round((on.apps / on.a_prev).median(), 2), round((on.a_next / on.a_prev).median(), 2))
print(on[["iso3", "year", "deaths_best", "a_prev", "apps", "a_next"]].to_string(index=False))
base = p[(p.a_prev >= 100)]
print("baseline median ratio t/t-1 over all origin-years:", round((base.apps / base.a_prev).median(), 2))

print("\n=== D. STOCKS vs FLOWS / 2025 ===")
g = fd.groupby("year")[["refugees", "asylum-seekers", "idps"]].sum()
print(g.tail(6))
print("Ukraine refugees stock by year vs Ukrainian new asylum applications:")
print(pd.DataFrame({
    "refugee_stock": fd[fd.country_of_origin_iso == "UKR"].groupby("year").refugees.sum(),
    "new_asylum_apps": new[new.country_of_origin_iso == "UKR"].groupby("year").applied.sum(),
}).loc[2012:])
print("2025 reporting: asylum countries in apps by year:", app.groupby("year").country_of_asylum_iso.nunique().tail(4).to_dict())
big24 = app[app.year == 2024].groupby("country_of_asylum").applied.sum().nlargest(10)
b25 = app[app.year == 2025].groupby("country_of_asylum").applied.sum()
print("2025/2024 ratio for top-10 2024 asylum countries:\n", (b25.reindex(big24.index) / big24).round(2))
