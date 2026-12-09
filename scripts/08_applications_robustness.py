"""Robustness checks on applications and displacement: row structure, growth vs reporting
coverage, 2025 completeness, low-conflict origin shares, stocks vs flows."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 40)
import os
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("UNHCR_DATA_DIR", REPO.parent))  # folder holding the raw CSVs
os.chdir(DATA)
OUT = str(REPO / "outputs") + "/"
def load(path):
    df = pd.read_csv(path, keep_default_na=False)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    for c in df.select_dtypes("object"): df[c] = df[c].str.strip()
    return df
app = load("asylum_applications_1951_2025.csv"); fd = load("forced_displacement_1951_2025_correct.csv")
g = pd.read_csv(OUT + "06_ged_panel_extended.csv", keep_default_na=False)
raw = pd.read_csv("asylum_applications_1951_2025.csv", keep_default_na=False)
print("raw origin names with leading/trailing whitespace:", sorted(set(n for n in raw["Country of Origin"].unique() if n != n.strip()))[:20])
new = app[app.application_type=="N"]

print("\n===== Row structure =====")
print("exact duplicate rows:", app.duplicated().sum(), "| dup on all keys excl applied:", app.duplicated([c for c in app.columns if c!="applied"]).sum())
print("N by decision_level:\n", new.groupby("decision_level").applied.sum().sort_values(ascending=False))
k = ["year","country_of_asylum_iso","country_of_origin_iso"]
n06 = new[new.year>=2006]
lv = n06.groupby(k).decision_level.nunique(); pc = n06.groupby(k).app_pc.nunique(); pt = n06.groupby(k).procedure_type.nunique()
cell = n06.groupby(k).applied.sum()
print("N cells 2006+:", len(cell), "| cells with >1 decision_level:", (lv>1).sum(), f"({cell[lv>1].sum()/cell.sum():.3f} of volume)", "| >1 app_pc:", (pc>1).sum(), f"({cell[pc>1].sum()/cell.sum():.3f})", "| >1 procedure:", (pt>1).sum(), f"({cell[pt>1].sum()/cell.sum():.3f})")
x = n06[n06.set_index(k).index.isin(lv[lv>1].index)]
print("multi-level N cells: volume by asylum country\n", x.groupby("country_of_asylum").applied.sum().nlargest(8))
print("multi-level N cells: level combos\n", x.groupby(k).decision_level.apply(lambda s: "+".join(sorted(set(s)))).value_counts().head(8))
print("N by non-FI levels by year share:", (n06[~n06.decision_level.isin(["FI"])].groupby("year").applied.sum()/n06.groupby("year").applied.sum()).round(2).to_dict())
print("apps by type by year (thousands):\n", (app.pivot_table(index="year", columns="application_type", values="applied", aggfunc="sum", fill_value=0)/1e3).round(0))
print("N cases(C) share by year:", (new[new.app_pc=="C"].groupby("year").applied.sum()/new.groupby("year").applied.sum()).round(3).to_dict())

print("\n===== Growth vs reporting coverage =====")
rep = new.groupby("year").country_of_asylum_iso.nunique(); repall = app.groupby("year").country_of_asylum_iso.nunique()
print("asylum countries reporting any row / type-N row per year:\n", pd.DataFrame({"any": repall, "N": rep}).T)
piv = new[new.year.between(2006,2024)].pivot_table(index="country_of_asylum_iso", columns="year", values="applied", aggfunc="sum")
for y0 in (2006, 2008):
    bal = piv.loc[:, y0:2024].dropna()
    s = bal.sum()
    print(f"balanced panel of asylum countries reporting N every year {y0}-2024: n={len(bal)}; share of 2023 total: {s[2023]/piv[2023].sum():.3f}")
    print("   yearly (k):", (s/1e3).round(0).to_dict())
    print(f"   2008-09 avg -> 2023: {s[2023]/s[[2008,2009]].mean():.2f}x ; -> 2024: {s[2024]/s[[2008,2009]].mean():.2f}x ; unbalanced: {piv[2023].sum()/piv[[2008,2009]].sum().mean():.2f}x")
tot = piv.sum()
print("ratio 2023/avg(2008-09) all:", round(tot[2023]/tot[[2008,2009]].mean(),2), "| 2023/2015:", round(tot[2023]/tot[2015],2), "| avg 2022-24 / avg 2015-16:", round(tot[[2022,2023,2024]].mean()/tot[[2015,2016]].mean(),2))
# who accounts for growth 2008-09 avg -> 2023
d = (piv[2023].fillna(0) - piv[[2008,2009]].fillna(0).mean(axis=1)).sort_values(ascending=False)
print("growth 2008-09avg->2023 total:", int(d.sum()), "| top contributors:\n", pd.DataFrame({"delta": d, "share": d/d.sum(), "first_N_year": piv.notna().idxmax(axis=1), "avg0809": piv[[2008,2009]].mean(axis=1), "y2023": piv[2023]}).head(12).round(3))
newrep = piv[piv[[2008,2009]].isna().all(axis=1)]
print("countries with NO type-N rows in 2008-09 but rows in 2023: n=", newrep[2023].notna().sum(), " 2023 volume:", int(newrep[2023].sum()), f"({newrep[2023].sum()/tot[2023]:.3f} of 2023)")
print(newrep[2023].nlargest(8))
# USA detail
us = app[app.country_of_asylum_iso=="USA"]
print("USA by year x app type (k):\n", (us.pivot_table(index="year", columns=["application_type","app_pc"], values="applied", aggfunc="sum", fill_value=0)/1e3).round(0))
print("ex-USA N: 2008-09 avg -> 2023:", round((tot[2023]-piv.loc['USA',2023])/(tot[[2008,2009]].mean()-piv.loc['USA',[2008,2009]].mean()),2))
# were 2008-09 big rows in other types (V etc) -> all rows comparisons
allr = app.groupby("year").applied.sum()
print("ALL rows: 2023/avg(2008-09):", round(allr[2023]/allr[[2008,2009]].mean(),2), "| 2023/avg(2000-02):", round(allr[2023]/allr[[2000,2001,2002]].mean(),2), "| 2023 / 2015:", round(allr[2023]/allr[2015],2))
nn = app[app.application_type.isin(["N","V","NA","NR"])].groupby("year").applied.sum()
print("N+V+NA+NR by year (k):", (nn/1e3).round(0).to_dict())
# cases->persons: countries reporting N in cases
c = new[new.app_pc=="C"].groupby(["country_of_asylum","year"]).applied.sum().unstack(fill_value=0)
print("N reported as cases, top countries total:\n", c.sum(axis=1).nlargest(6), "\n USA cases by yr:", c.loc["United States of America"].to_dict() if "United States of America" in c.index else None)

print("\n===== 2025 completeness =====")
a24 = app[app.year==2024].groupby("country_of_asylum_iso").applied.sum(); a25 = app[app.year==2025].groupby("country_of_asylum_iso").applied.sum()
both = pd.DataFrame({"a24": a24, "a25": a25})
print("countries 2024:", a24.size, "2025:", a25.size, "| in 2024 not 2025:", both.a25.isna().sum(), "with 2024 volume", int(both[both.a25.isna()].a24.sum()), f"({both[both.a25.isna()].a24.sum()/a24.sum():.3f})")
print("largest missing in 2025:\n", both[both.a25.isna()].a24.nlargest(8))
b = both.dropna(); r = b.a25/b.a24
print("common set n=", len(b), "sum25/sum24 =", round(b.a25.sum()/b.a24.sum(),3), "| median ratio:", round(r.median(),3), "| ratio quartiles (countries >=5000 in 2024):", r[b.a24>=5000].quantile([.1,.25,.5,.75,.9]).round(2).to_dict())
print("share of countries(>=5000) with ratio >0.8:", round((r[b.a24>=5000]>0.8).mean(),3), "| implied annualised (x2) change on common set:", round(2*b.a25.sum()/b.a24.sum()-1,3))
print("2025 forced displacement rows vs 2024:", (fd.year==2025).sum(), (fd.year==2024).sum())
# earlier same check: is H1 typically ~half? cannot test (no monthly data)
print("columns for any date/month info:", list(app.columns))

print("\n===== Low-conflict origin share over time / thresholds =====")
p = new[new.year.between(2006,2024)]
print("Unknown/stateless share of N 2006-24:", round(p[p.country_of_origin_iso.isin(["UNK","XXA"])].applied.sum()/p.applied.sum(),3))
p = p[~p.country_of_origin_iso.isin(["UNK","XXA"])].groupby(["country_of_origin_iso","year"]).applied.sum().rename("apps").reset_index().rename(columns={"country_of_origin_iso":"iso3"})
p = p.merge(g[["iso3","year","deaths","d_state","d_nonstate","d_onesided"]], on=["iso3","year"], how="left").fillna(0)
ever = g[g.year.between(2006,2024)].groupby("iso3").deaths.sum(); ever89 = g.groupby("iso3").deaths.sum(); ever00 = g[g.year.between(2000,2024)].groupby("iso3").deaths.sum()
T = p.apps.sum()
for th in (25,100,1000,5000,10000,25000):
    print(f"share from origins with <{th} GED deaths: 2006-24 window {p[p.iso3.map(ever).fillna(0)<th].apps.sum()/T:.3f} | 2000-24 window {p[p.iso3.map(ever00).fillna(0)<th].apps.sum()/T:.3f} | 1989-2024 window {p[p.iso3.map(ever89).fillna(0)<th].apps.sum()/T:.3f}")
# trailing 5y deaths window
gg = g.set_index(["iso3","year"]).deaths
def trail(r): return sum(gg.get((r.iso3, y), 0) for y in range(int(r.year)-4, int(r.year)+1))
p["d5"] = p.apply(trail, axis=1)
p["per"] = pd.cut(p.year, [2005,2010,2015,2019,2021,2024], labels=["2006-10","2011-15","2016-19","2020-21","2022-24"])
t = p.groupby("per").apply(lambda d: pd.Series({"apps_M": d.apps.sum()/1e6, "share_0_deaths_that_year": d[d.deaths==0].apps.sum()/d.apps.sum(), "share_<25": d[d.deaths<25].apps.sum()/d.apps.sum(),
     "share_<1000 in trailing 5y": d[d.d5<1000].apps.sum()/d.apps.sum(), "share_<100 in trailing 5y": d[d.d5<100].apps.sum()/d.apps.sum(), "share_origin<1000 whole 2000-24": d[d.iso3.map(ever00).fillna(0)<1000].apps.sum()/d.apps.sum(),
     "share_>=1000 that yr": d[d.deaths>=1000].apps.sum()/d.apps.sum()}))
print(t.round(3)); t.to_csv(OUT+"08_low_conflict_share_by_period.csv")
ty = p.groupby("year").apply(lambda d: pd.Series({"lt1000_5y": d[d.d5<1000].apps.sum()/d.apps.sum(), "origin_lt1000_whole": d[d.iso3.map(ever00).fillna(0)<1000].apps.sum()/d.apps.sum()}))
print(ty.round(2).T)
# excluding USA as destination (Latin American flows) and South Africa (Zimbabwe)
pn = new[new.year.between(2006,2024) & ~new.country_of_origin_iso.isin(["UNK","XXA"])]
for lab, m in [("all", pn), ("excl USA as asylum", pn[pn.country_of_asylum_iso!="USA"]), ("USA only", pn[pn.country_of_asylum_iso=="USA"]), ("EU-ish: DEU FRA ITA ESP GRC SWE GBR AUT BEL NLD CHE", pn[pn.country_of_asylum_iso.isin("DEU FRA ITA ESP GRC SWE GBR AUT BEL NLD CHE".split())])]:
    print(f"low-conflict(<1000, 2000-24) share, {lab}: {m[m.country_of_origin_iso.map(ever00).fillna(0)<1000].applied.sum()/m.applied.sum():.3f}  (volume {m.applied.sum()/1e6:.1f}M)")
# what if organised-crime countries are treated as violent: reclassify using homicide-type knowledge is speculation; show which low-conflict origins dominate
low = p[p.iso3.map(ever00).fillna(0)<1000].groupby("iso3").apps.sum().nlargest(15)
print("largest 'low-conflict' origins (share of all N):\n", (low/T).round(3).to_dict())
print("MEX deaths 2006-24 by type:", g[(g.iso3=="MEX")&g.year.between(2006,2024)][["d_state","d_nonstate","d_onesided"]].sum().to_dict(), "| MEX apps:", int(p[p.iso3=="MEX"].apps.sum()))

print("\n===== Stocks vs flows =====")
fd["intl"] = fd.refugees + fd["asylum-seekers"] + fd["other_people_in_need_of_international_protection"]
so = fd.groupby(["country_of_origin_iso","year"])[["refugees","asylum-seekers","other_people_in_need_of_international_protection","idps","intl"]].sum()
no = new.groupby(["country_of_origin_iso","year"]).applied.sum()
rows = []
for iso,(a,b) in {"UKR":(2021,2022),"UKR ":(2013,2015),"SYR":(2010,2015),"VEN":(2014,2019),"AFG":(2020,2023),"SSD":(2012,2017),"MMR":(2016,2018),"SDN":(2022,2024),"ERI":(2008,2015),"COD":(2015,2024),"SOM":(2006,2012),"NIC":(2017,2023),"HND":(2014,2023)}.items():
    i = iso.strip(); s0, s1 = so.loc[(i,a)], so.loc[(i,b)]
    rows.append(dict(origin=i, period=f"{a}->{b}", d_refugee_stock=int(s1.refugees-s0.refugees), d_refugee_plus_OIP=int(s1.refugees+s1.iloc[2]-s0.refugees-s0.iloc[2]), d_idps=int(s1.idps-s0.idps),
                     new_apps_in_period=int(no.loc[i].loc[a+1:b].sum())))
r = pd.DataFrame(rows); r["apps/(d_ref+OIP)"] = (r.new_apps_in_period/r.d_refugee_plus_OIP).round(2); print(r.to_string(index=False)); r.to_csv(OUT+"08_stock_change_vs_apps.csv", index=False)
gt = fd.groupby("year")[["refugees","asylum-seekers","idps","other_people_in_need_of_international_protection"]].sum()
print(gt.loc[[2010,2015,2020,2024,2025]])
# does conflict predict displacement stocks better than it predicts asylum applications?
print("\n-- conflict -> displacement stock (origin-year), rolling one-step 2013-24 --")
def test(series, label, y0=2006):
    q = series.rename("v").reset_index(); q.columns=["iso3","year","v"]; q = q[q.year.between(y0,2024) & ~q.iso3.isin(["UNK","XXA"])]
    idx = pd.MultiIndex.from_product([q.iso3.unique(), range(y0,2025)], names=["iso3","year"]); q = q.set_index(["iso3","year"]).reindex(idx, fill_value=0).reset_index()
    q = q.merge(g[["iso3","year","deaths","events"]], on=["iso3","year"], how="left").fillna(0).sort_values(["iso3","year"])
    q["la"]=np.log1p(q.v); q["ld"]=np.log1p(q.deaths)
    for c in ("la","ld"):
        for k_ in (1,2): q[f"{c}{k_}"]=q.groupby("iso3")[c].shift(k_)
    q = q.dropna(); out = {}
    P = {"RW":[], "AR2":[], "AR2+lag deaths":[], "AR2+same-yr deaths":[]}; te_all=[]
    def ols(tr,te,cols):
        X=np.column_stack([np.ones(len(tr))]+[tr[c] for c in cols]); b=np.linalg.lstsq(X,tr.la,rcond=None)[0]; return np.column_stack([np.ones(len(te))]+[te[c] for c in cols])@b
    for Ty in range(2013,2025):
        tr, te = q[q.year<Ty], q[q.year==Ty]; te_all.append(te)
        P["RW"].append(te.la1.values); P["AR2"].append(ols(tr,te,["la1","la2"])); P["AR2+lag deaths"].append(ols(tr,te,["la1","la2","ld1","ld2"])); P["AR2+same-yr deaths"].append(ols(tr,te,["la1","la2","ld","ld1"]))
    te = pd.concat(te_all)
    for n,f in P.items():
        f=np.concatenate(f); e=te.la.values-f; rawe=np.abs(te.v.values-np.clip(np.expm1(f),0,None))
        out[n]=dict(R2_log=1-(e**2).sum()/((te.la-te.la.mean())**2).sum(), MAE_log=np.abs(e).mean(), WAPE=rawe.sum()/te.v.sum())
    print(label, "\n", pd.DataFrame(out).T.round(4))
test(so.intl, "refugees+asylum-seekers+OIP stock by origin")
test(so.idps, "IDP stock by origin")
# flows: positive change in intl stock
ds = so.intl.groupby(level=0).diff().clip(lower=0).dropna()
test(ds, "positive annual increase in refugee+AS+OIP stock by origin (flow proxy)", y0=2006)
di = so.idps.groupby(level=0).diff().clip(lower=0).dropna()
test(di, "positive annual increase in IDP stock (flow proxy)", y0=2006)
