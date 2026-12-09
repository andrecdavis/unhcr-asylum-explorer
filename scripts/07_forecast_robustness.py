"""Robustness of the forecast result: does conflict improve out-of-sample forecasts of new
asylum applications under other conflict measures, models, splits, weightings and horizons?"""
import numpy as np, pandas as pd, warnings
from sklearn.ensemble import HistGradientBoostingRegressor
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
app = load("asylum_applications_1951_2025.csv")
g = pd.read_csv(OUT + "06_ged_panel_extended.csv", keep_default_na=False)
con = pd.read_csv(OUT + "conflict_country_year.csv", keep_default_na=False)
gw2iso = dict(zip(con.country_id, con.iso3))
# UCDP/PRIO intensity by location GW code
u = pd.read_csv("UcdpPrioConflict_v25_1.csv", keep_default_na=False)
u["gw"] = u.gwno_loc.astype(str).str.split(",")
u = u.explode("gw"); u["gw"] = u.gw.str.strip().astype(int); u["iso3"] = u.gw.map(gw2iso)
print("UCDP/PRIO rows with unmapped gw (2000+):", u[(u.year>=2000)&u.iso3.isna()].location.unique())
up = u.dropna(subset=["iso3"]).groupby(["iso3","year"]).agg(intensity=("intensity_level","max"), nconf=("conflict_id","nunique")).reset_index()

def build(target_filter, y0, variant=None):
    a = app[target_filter & app.year.between(y0, 2024) & ~app.country_of_origin_iso.isin(["UNK","XXA"])]
    oy = a.groupby(["country_of_origin_iso","year"]).applied.sum().rename("apps").reset_index().rename(columns={"country_of_origin_iso":"iso3"})
    idx = pd.MultiIndex.from_product([oy.iso3.unique(), range(y0, 2025)], names=["iso3","year"])
    p = oy.set_index(["iso3","year"]).reindex(idx, fill_value=0).reset_index()
    gg = g.copy()
    if variant == "pse":   # attribute Israel-located deaths to PSE origin as well
        x = gg[gg.iso3=="ISR"].copy(); x["iso3"]="PSE"; gg = pd.concat([gg,x])
    p = p.merge(gg, on=["iso3","year"], how="left").merge(up, on=["iso3","year"], how="left")
    cc = ["deaths","high","civ","events","d_state","d_nonstate","d_onesided","intensity","nconf"]
    p[cc] = p[cc].fillna(0)
    p = p.sort_values(["iso3","year"]).reset_index(drop=True)
    p["la"] = np.log1p(p.apps)
    for c in ["deaths","civ","events","d_state","d_nonstate","d_onesided"]:
        p["l_"+c] = np.log1p(p[c])
    gb = p.groupby("iso3")
    p["d_prev"] = gb.deaths.shift(1)
    p["onset"] = ((p.d_prev < 100) & (p.deaths >= 1000)).astype(float)
    p["escal"] = ((p.deaths >= 2*p.d_prev.fillna(0)+25) & (p.deaths>=100)).astype(float)
    p["war"] = (p.deaths >= 1000).astype(float)
    base = ["la","l_deaths","l_civ","l_events","l_d_state","l_d_nonstate","l_d_onesided","intensity","nconf","onset","escal","war"]
    for c in base:
        for k in (1,2,3):
            p[f"{c}_lag{k}"] = p.groupby("iso3")[c].shift(k)
    p["dld_lag1"] = p.l_deaths_lag1 - p.l_deaths_lag2
    p["dld0"] = p.l_deaths - p.l_deaths_lag1
    return p

AR = ["la_lag1","la_lag2"]
SPECS = {
 "AR2": AR,
 "AR2+deaths(l1,l2)": AR+["l_deaths_lag1","l_deaths_lag2"],
 "AR2+events(l1,l2)": AR+["l_events_lag1","l_events_lag2"],
 "AR2+civ deaths(l1,l2)": AR+["l_civ_lag1","l_civ_lag2"],
 "AR2+onesided(l1,l2)": AR+["l_d_onesided_lag1","l_d_onesided_lag2"],
 "AR2+UCDP/PRIO intensity(l1,l2)": AR+["intensity_lag1","intensity_lag2","nconf_lag1"],
 "AR2+onset/escal/war dummies(l1)": AR+["onset_lag1","escal_lag1","war_lag1"],
 "AR2+ALL lagged conflict": AR+["l_deaths_lag1","l_deaths_lag2","l_civ_lag1","l_events_lag1","l_d_onesided_lag1","l_d_nonstate_lag1","intensity_lag1","onset_lag1","escal_lag1","dld_lag1"],
 "AR2+ALL same-year conflict [nowcast]": AR+["l_deaths","l_deaths_lag1","l_civ","l_events","l_d_onesided","intensity","onset","escal","dld0"],
 "conflict only (lagged)": ["l_deaths_lag1","l_deaths_lag2","l_events_lag1","intensity_lag1"],
}
def fit_ols(tr, te, cols, y="la"):
    X = np.column_stack([np.ones(len(tr))]+[tr[c] for c in cols]); b = np.linalg.lstsq(X, tr[y], rcond=None)[0]
    return np.column_stack([np.ones(len(te))]+[te[c] for c in cols]) @ b
def fit_gbm(tr, te, cols):
    # predict the change so the tree is anchored on the random walk
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, min_samples_leaf=20, random_state=0)
    m.fit(tr[cols], tr.la - tr.la_lag1); return te.la_lag1.values + m.predict(te[cols])
def preds(tr, te, gbm=True):
    r = {"random walk": te.la_lag1.values}
    for n, c in SPECS.items(): r[n] = fit_ols(tr, te, c)
    if gbm:
        r["GBM AR only"] = fit_gbm(tr, te, AR+["la_lag3"])
        r["GBM AR+ALL lagged conflict"] = fit_gbm(tr, te, SPECS["AR2+ALL lagged conflict"]+["la_lag3"])
        r["GBM AR+ALL same-year [nowcast]"] = fit_gbm(tr, te, SPECS["AR2+ALL same-year conflict [nowcast]"]+["la_lag3"])
    return r
def metrics(te, pr, mask=None):
    if mask is None: mask = np.ones(len(te), bool)
    y, a = te.la.values[mask], te.apps.values[mask]
    rows = {}
    for n, f in pr.items():
        f = f[mask]; e = y - f; raw = np.abs(a - np.clip(np.expm1(f), 0, None))
        rows[n] = dict(R2_log=1-(e**2).sum()/((y-y.mean())**2).sum(), MAE_log=np.abs(e).mean(),
                       MAE_persons=raw.mean(), WAPE=raw.sum()/a.sum(), wMAE_log=(np.abs(e)*a).sum()/a.sum())
    return pd.DataFrame(rows).T
def rolling(p, years, start, gbm=True):
    q = p.dropna(subset=["la_lag3"]) if gbm else p.dropna(subset=["la_lag2"])
    tes, prs = [], {}
    for T in years:
        tr, te = q[(q.year>=start)&(q.year<T)], q[q.year==T]
        r = preds(tr, te, gbm); tes.append(te)
        for k,v in r.items(): prs.setdefault(k, []).append(v)
    return pd.concat(tes), {k: np.concatenate(v) for k,v in prs.items()}

new = app.application_type=="N"
p = build(new, 2006)
q = p.dropna(subset=["la_lag3"])
print("panel", p.shape, "origins", p.iso3.nunique(), "share zeros in apps:", round((p.apps==0).mean(),3))
allres = []
def show(tag, te, pr, mask=None):
    m = metrics(te, pr, mask).round(4); m.insert(0, "test", tag); allres.append(m.reset_index().rename(columns={"index":"model"}))
    print(f"\n--- {tag} (n={len(te) if mask is None else int(mask.sum())}) ---\n", m.drop(columns="test"))

print("\n===== 1. Main split: train <=2019, test 2020-24 =====")
tr, te = q[q.year<=2019], q[q.year>=2020]
pr = preds(tr, te)
show("fixed 2020-24 all origins", te, pr)
vol = tr.groupby("iso3").apps.sum(); top30 = set(vol.nlargest(30).index)
show("fixed 2020-24 top30 origins (by train volume)", te, pr, te.iso3.isin(top30).values)
show("fixed 2020-24 excl UKR", te, pr, (te.iso3!="UKR").values)
show("fixed 2022-24 only (post-COVID)", te, pr, (te.year>=2022).values)
show("fixed 2020-24 origin-years apps>=1000", te, pr, (te.apps>=1000).values)

print("\n===== 2. Other splits =====")
for a,b,c in [(2009,2014,2019),(2009,2011,2015),(2009,2016,2019)]:
    tr2, te2 = q[q.year.between(a,b)], q[q.year.between(b+1,c)]
    show(f"train {a}-{b}, test {b+1}-{c}", te2, preds(tr2, te2))
print("\n===== 3. Rolling one-step-ahead, each test year 2013..2024, expanding window =====")
teR, prR = rolling(p, range(2013,2025), 2009)
show("rolling 2013-24 all", teR, prR)
volR = p[p.year<=2012].groupby("iso3").apps.sum(); top30R = set(volR.nlargest(30).index)
show("rolling 2013-24 top30 (by <=2012 volume)", teR, prR, teR.iso3.isin(top30R).values)
show("rolling 2013-19 (pre-COVID)", teR, prR, (teR.year<=2019).values)
show("rolling 2013-24 excl 2020,2021", teR, prR, (~teR.year.isin([2020,2021])).values)
# surges: where actual changed by >2x vs last year (ex-post subset; where RW fails by construction)
surge = (teR.apps >= 2*np.expm1(teR.la_lag1)) & (teR.apps>=1000)
show("rolling: surge origin-years (apps>=2x prev & >=1000) [ex-post subset]", teR, prR, surge.values)
# ex-ante subset: origin-years where lagged conflict escalated/onset
exante = (teR.escal_lag1==1)|(teR.onset_lag1==1)
show("rolling: origin-years following escalation/onset at t-1 [ex-ante subset]", teR, prR, exante.values)
exante0 = (teR.escal==1)|(teR.onset==1)
show("rolling: origin-years with escalation/onset in SAME year [nowcast subset]", teR, prR, exante0.values)
# by year: persons MAE RW vs AR2+ALL
by = []
for y, idx in teR.groupby("year").indices.items():
    mk = np.zeros(len(teR), bool); mk[idx]=True; m = metrics(teR, prR, mk)
    by.append(pd.Series({"RW_WAPE": m.loc["random walk","WAPE"], "AR2_WAPE": m.loc["AR2","WAPE"], "AR2+ALLlag_WAPE": m.loc["AR2+ALL lagged conflict","WAPE"],
       "GBM_AR_WAPE": m.loc["GBM AR only","WAPE"], "GBM+conf_WAPE": m.loc["GBM AR+ALL lagged conflict","WAPE"], "nowcast_WAPE": m.loc["AR2+ALL same-year conflict [nowcast]","WAPE"],
       "AR2_R2": m.loc["AR2","R2_log"], "AR2+ALLlag_R2": m.loc["AR2+ALL lagged conflict","R2_log"]}, name=y))
print("\nby test year:\n", pd.DataFrame(by).round(3))

print("\n===== 4. Bootstrap by origin (rolling 2013-24): is AR2+conflict better than AR2? =====")
rng = np.random.default_rng(0)
isos = teR.iso3.values; uniq = np.unique(isos); pos = {i: np.where(isos==i)[0] for i in uniq}
def boot(nameA, nameB, B=1000):
    y, a = teR.la.values, teR.apps.values
    eA, eB = np.abs(y-prR[nameA]), np.abs(y-prR[nameB])
    rA, rB = np.abs(a-np.clip(np.expm1(prR[nameA]),0,None)), np.abs(a-np.clip(np.expm1(prR[nameB]),0,None))
    d1, d2 = [], []
    for _ in range(B):
        ix = np.concatenate([pos[i] for i in rng.choice(uniq, len(uniq))])
        d1.append(eB[ix].mean()-eA[ix].mean()); d2.append((rB[ix].sum()-rA[ix].sum())/a[ix].sum())
    return (eB.mean()-eA.mean(), np.percentile(d1,[2.5,97.5]), (rB.sum()-rA.sum())/a.sum(), np.percentile(d2,[2.5,97.5]))
for A,Bn in [("AR2","AR2+deaths(l1,l2)"),("AR2","AR2+ALL lagged conflict"),("AR2","AR2+ALL same-year conflict [nowcast]"),("GBM AR only","GBM AR+ALL lagged conflict"),("GBM AR only","GBM AR+ALL same-year [nowcast]"),("random walk","AR2+ALL lagged conflict")]:
    d, ci, w, cw = boot(A,Bn)
    print(f"{Bn} minus {A}: dMAE_log={d:+.4f} CI[{ci[0]:+.4f},{ci[1]:+.4f}] | dWAPE={w:+.4f} CI[{cw[0]:+.4f},{cw[1]:+.4f}]")

print("\n===== 5. In-sample inference: is lagged conflict statistically related to app growth? (cluster by origin) =====")
import statsmodels.formula.api as smf
qq = q[q.year>=2009].copy(); qq["dla"] = qq.la-qq.la_lag1
for f in ["la ~ la_lag1 + la_lag2 + l_deaths_lag1 + l_deaths_lag2", "la ~ la_lag1 + la_lag2 + l_deaths + l_deaths_lag1",
          "la ~ la_lag1 + la_lag2 + dld0 + dld_lag1 + C(year)", "la ~ la_lag1 + la_lag2 + onset + onset_lag1 + escal + escal_lag1 + C(year)",
          "la ~ l_deaths + l_deaths_lag1 + l_deaths_lag2 + C(iso3) + C(year)"]:
    r = smf.ols(f, qq).fit(cov_type="cluster", cov_kwds={"groups": qq.iso3})
    keep = [k for k in r.params.index if not k.startswith("C(") and k!="Intercept"]
    print(f, "| R2", round(r.rsquared,3)); print(pd.DataFrame({"coef": r.params[keep], "se": r.bse[keep], "p": r.pvalues[keep]}).round(4))
# restrict to origins with any conflict
anyc = q.groupby("iso3").deaths.sum(); cz = set(anyc[anyc>=1000].index)
r = smf.ols("la ~ la_lag1 + la_lag2 + dld0 + dld_lag1 + C(year)", qq[qq.iso3.isin(cz)]).fit(cov_type="cluster", cov_kwds={"groups": qq[qq.iso3.isin(cz)].iso3})
print("conflict origins only (>=1000 deaths, n origins", len(cz), "):", r.params[["dld0","dld_lag1"]].round(4).to_dict(), r.pvalues[["dld0","dld_lag1"]].round(4).to_dict())

print("\n===== 6. Longer horizon (h=2,3): forecast la_t from info at t-h =====")
for h in (2,3):
    z = p.copy()
    for c in ["la","l_deaths","l_events","intensity","onset","escal","l_civ"]:
        z[c+"_h"] = z.groupby("iso3")[c].shift(h); z[c+"_h1"] = z.groupby("iso3")[c].shift(h+1)
    z = z.dropna(subset=["la_h1"]); tes=[]; P={"RW(h)":[], "AR":[], "AR+conflict":[]}
    for T in range(2014,2025):
        tr_, te_ = z[(z.year>=2010)&(z.year<=T-h)], z[z.year==T]   # only targets observable at forecast time
        P["RW(h)"].append(te_.la_h.values); P["AR"].append(fit_ols(tr_, te_, ["la_h","la_h1"]))
        P["AR+conflict"].append(fit_ols(tr_, te_, ["la_h","la_h1","l_deaths_h","l_deaths_h1","l_events_h","intensity_h","onset_h","escal_h","l_civ_h"])); tes.append(te_)
    teh = pd.concat(tes); P = {k: np.concatenate(v) for k,v in P.items()}
    show(f"rolling h={h} 2014-24 all", teh, P); show(f"rolling h={h} top30", teh, P, teh.iso3.isin(top30R).values)

print("\n===== 7. Robustness of target/measure =====")
pp = build(new, 2006, variant="pse"); t_, r_ = rolling(pp, range(2013,2025), 2009, gbm=False)
print("PSE given ISR-located deaths: AR2 vs AR2+ALL lagged, WAPE/R2:", metrics(t_, r_).loc[["AR2","AR2+ALL lagged conflict"],["R2_log","WAPE","MAE_log"]].round(4).to_dict("index"))
pa = build(app.application_type.isin(["N","V","NA","NR"]) , 2000); t_, r_ = rolling(pa, range(2006,2025), 2002, gbm=False)
show("ALT TARGET N+V+NA+NR 2000-24, rolling 2006-24", t_, {k: r_[k] for k in ["random walk","AR2","AR2+deaths(l1,l2)","AR2+ALL lagged conflict","AR2+ALL same-year conflict [nowcast]"]})
ppers = build(new & (app.app_pc=="P"), 2006); t_, r_ = rolling(ppers, range(2013,2025), 2009, gbm=False)
show("persons only (P), rolling 2013-24", t_, {k: r_[k] for k in ["random walk","AR2","AR2+ALL lagged conflict","AR2+ALL same-year conflict [nowcast]"]})
# drop always-tiny origins (zero-heavy log1p issue): origins with >=500 apps/yr mean
bigo = set(p.groupby("iso3").apps.mean().loc[lambda s: s>=500].index)
show(f"rolling 2013-24 origins with mean>=500/yr (n={len(bigo)})", teR, prR, teR.iso3.isin(bigo).values)
pd.concat(allres).to_csv(OUT+"07_forecast_stress_tests.csv", index=False)

print("\n===== 8. Aggregate (global total) forecast error, rolling: sum of predicted persons vs actual =====")
for n in ["random walk","AR2","AR2+ALL lagged conflict","GBM AR only","GBM AR+ALL lagged conflict","AR2+ALL same-year conflict [nowcast]"]:
    t = teR.assign(f=np.clip(np.expm1(prR[n]),0,None)).groupby("year")[["apps","f"]].sum()
    print(f"{n:45s} mean abs % err of global total: {((t.f-t.apps).abs()/t.apps).mean():.3f}")
