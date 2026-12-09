"""Robustness checks on decisions: growth contributors by destination, protection-rate variants,
leave-one-out expected rates by origin mix, single-nationality comparisons."""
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
app = load("asylum_applications_1951_2025.csv"); dec = load("asylum_decisions_1951_2025.csv")
dec["sub"] = dec.dec_recognized + dec.dec_other + dec.dec_rejected; dec["pos"] = dec.dec_recognized + dec.dec_other
dec["mismatch"] = (dec["sub"] + dec.dec_closed) != dec.dec_total
def rates(d):
    s = d[["dec_recognized","dec_other","dec_rejected","dec_closed","dec_total","sub","pos"]].sum()
    return pd.Series({"decisions": s.dec_total, "substantive": s["sub"], "recog": s.dec_recognized/s["sub"], "protect": s.pos/s["sub"], "closed_share": s.dec_closed/s.dec_total, "closed_share_alt": s.dec_closed/(s["sub"]+s.dec_closed)})

print("===== Growth contributors by destination =====")
new = app[app.application_type=="N"]
piv = new[new.year.between(2006,2024)].pivot_table(index="country_of_asylum", columns="year", values="applied", aggfunc="sum")
d = (piv[2023].fillna(0) - piv[[2008,2009]].mean(axis=1).fillna(0))
t = pd.DataFrame({"avg0809": piv[[2008,2009]].mean(axis=1), "y2015": piv[2015], "y2023": piv[2023], "delta": d, "share_of_growth": d/d.sum()}).sort_values("delta", ascending=False)
print(t.head(10).round(3)); print(t.tail(4).round(3))
print("South Africa N by year:", piv.loc["South Africa"].dropna().astype(int).to_dict())

print("\n===== Protection-rate variants =====")
print("mismatch rows:", dec.mismatch.sum(), "| dec_total in them:", dec[dec.mismatch].dec_total.sum(), "| sum of (total - parts):", (dec.dec_total-dec["sub"]-dec.dec_closed)[dec.mismatch].sum())
print("dec_pc volumes:", dec.groupby("dec_pc").dec_total.sum().to_dict())
var = {"ALL 2000-2025": dec, "2000-2024 (drop partial 2025)": dec[dec.year<=2024], "persons only": dec[dec.dec_pc=="P"], "cases only": dec[dec.dec_pc=="C"], "drop mismatch rows": dec[~dec.mismatch],
       "first-instance-type levels (FI,NA,FA,IN,EO,TA)": dec[dec.dec_level.isin(["FI","NA","FA","IN","EO","TA"])], "FI only": dec[dec.dec_level=="FI"], "appeal/review (AR,JR,RA,BL,CA)": dec[dec.dec_level.isin(["AR","JR","RA","BL","CA"])],
       "persons, no mismatch, FI": dec[(dec.dec_pc=="P")&~dec.mismatch&(dec.dec_level=="FI")], "procedure G": dec[dec.procedure_type=="G"], "procedure U (UNHCR)": dec[dec.procedure_type=="U"], "procedure J": dec[dec.procedure_type=="J"],
       "2000-2009": dec[dec.year<=2009], "2010-2014": dec[dec.year.between(2010,2014)], "2015-2019": dec[dec.year.between(2015,2019)], "2020-2024": dec[dec.year.between(2020,2024)]}
r7 = pd.DataFrame({k: rates(v) for k,v in var.items()}).T; print(r7.round(3)); r7.to_csv(OUT+"09_decision_rate_variants.csv")
print("year range of protect rate (all levels):", dec.groupby("year").apply(rates).protect.round(2).to_dict())
print("unweighted mean across asylum countries (>=10k substantive, 2015+) of protect rate:", round(dec[dec.year>=2015].groupby("country_of_asylum").apply(rates).query("substantive>=10000").protect.mean(),3))
# level structure for big countries
big = dec[dec.year>=2015].groupby("country_of_asylum").dec_total.sum().nlargest(14).index
print("level mix (share of dec_total 2015+) top countries:\n", dec[(dec.year>=2015)&dec.country_of_asylum.isin(big)].pivot_table(index="country_of_asylum", columns="dec_level", values="dec_total", aggfunc="sum", fill_value=0).pipe(lambda x: x.div(x.sum(axis=1), axis=0)).round(2))
# same-case-at-several-levels: decisions vs N applications ratio 2015-2024 by country
ap = new[new.year.between(2015,2024)].groupby("country_of_asylum").applied.sum()
dd = dec[dec.year.between(2015,2024)].groupby("country_of_asylum").agg(dec_total=("dec_total","sum"), fi=("dec_total", lambda s: s[dec.loc[s.index,"dec_level"].isin(["FI","NA","FA","IN","EO","TA"])].sum()))
print("decisions / new applications 2015-24, top:\n", dd.assign(new_apps=ap, ratio=dd.dec_total/ap, fi_ratio=dd.fi/ap).loc[big].round(2))

print("\n===== Leave-one-out expected rates =====")
def loo_expected(d15, minsub=100_000, by_year=False, label=""):
    keys = ["country_of_origin_iso","year"] if by_year else ["country_of_origin_iso"]
    o = d15.groupby(keys)[["pos","sub"]].sum().rename(columns={"pos":"opos","sub":"osub"})
    co = d15.groupby(["country_of_asylum"]+keys)[["pos","sub"]].sum().reset_index().merge(o.reset_index(), on=keys)
    co["rate_incl"] = co.opos/co.osub
    co["rate_loo"] = (co.opos-co.pos)/(co.osub-co["sub"]).replace(0,np.nan)
    co["own_share"] = co["sub"]/co.osub
    out = co.groupby("country_of_asylum").apply(lambda g: pd.Series({"sub": g["sub"].sum(), "actual": g.pos.sum()/g["sub"].sum(),
        "exp_incl": (g["sub"]*g.rate_incl).sum()/g["sub"].sum(), "exp_loo": (g["sub"]*g.rate_loo).sum()/g.loc[g.rate_loo.notna(),"sub"].sum(),
        "loo_coverage": g.loc[g.rate_loo.notna(),"sub"].sum()/g["sub"].sum(), "own_share_wavg": (g["sub"]*g.own_share).sum()/g["sub"].sum()}))
    out = out[out["sub"]>=minsub]; out["gap_incl"]=out.actual-out.exp_incl; out["gap_loo"]=out.actual-out.exp_loo
    print(f"\n[{label}] n={len(out)} corr incl={out.actual.corr(out.exp_incl):.3f} | corr LOO={out.actual.corr(out.exp_loo):.3f} | spearman LOO={out.actual.corr(out.exp_loo, method='spearman'):.3f} | R2 LOO={out.actual.corr(out.exp_loo)**2:.2f}"
          f" | mean abs gap incl={out.gap_incl.abs().mean():.3f} LOO={out.gap_loo.abs().mean():.3f} | sd actual={out.actual.std():.3f}")
    return out
d15 = dec[dec.year>=2015]
o1 = loo_expected(d15, label="main spec, all levels, 2015+, >=100k")
print(o1.sort_values("gap_loo").round(3)); o1.to_csv(OUT+"09_leave_one_out_expected_rates.csv")
o2 = loo_expected(d15, by_year=True, label="origin x YEAR expected, LOO"); print(o2.sort_values("gap_loo")[["sub","actual","exp_loo","gap_loo","loo_coverage"]].round(3))
o3 = loo_expected(d15[(d15.dec_pc=="P")&~d15.mismatch], label="persons only, no mismatch rows")
o4 = loo_expected(d15[d15.dec_level.isin(["FI","NA","FA","IN","EO","TA"])], label="first-instance-type levels only"); print(o4.sort_values("gap_loo")[["sub","actual","exp_loo","gap_loo"]].round(3))
o5 = loo_expected(d15, minsub=20_000, label=">=20k threshold")
o6 = loo_expected(d15[d15.procedure_type=="G"], label="government procedures only")
o7 = loo_expected(d15[d15.year<=2024], label="2015-2024")
for nm in ["Japan","South Africa","Sweden","Canada","Mexico","Russian Federation","Brazil","Uganda","Belgium","France"]:
    print(f"{nm:20s}", " | ".join(f"{lab}: {o.loc[nm,'gap_loo']:+.3f}" if nm in o.index else f"{lab}: n/a" for lab,o in [("all",o1),("orig x yr",o2),("P,nomis",o3),("FI-type",o4),("G only",o6)]))
# recognition (refugee status only) version
d15r = d15.copy(); d15r["pos"] = d15r.dec_recognized; o8 = loo_expected(d15r, label="refugee-status-only rate (dec_other treated as not positive)")
print(o8.sort_values("gap_loo")[["actual","exp_loo","gap_loo"]].round(3).iloc[[0,1,2,3,-4,-3,-2,-1]])
print("Russia 2015+: by origin top3:", d15[d15.country_of_asylum=="Russian Federation"].groupby("country_of_origin")[["dec_recognized","dec_other","dec_rejected"]].sum().nlargest(3,"dec_other").to_dict("index"))
print("Japan 2015+ totals:", d15[d15.country_of_asylum=="Japan"][["dec_recognized","dec_other","dec_rejected","dec_closed"]].sum().to_dict())
print("South Africa 2015+ by year substantive:", d15[d15.country_of_asylum=="South Africa"].groupby("year")["sub"].sum().to_dict())

print("\n===== Single-nationality comparisons =====")
af = dec[(dec.country_of_origin_iso=="AFG")&(dec.year>=2015)]
u = af[af.country_of_asylum_iso=="USA"]; print("USA Afghans 2015+: sub", u["sub"].sum(), "pos", u.pos.sum(), "rate", round(u.pos.sum()/u["sub"].sum(),3), "| 2022-24 sub:", u[u.year.between(2022,2024)]["sub"].sum(), "| levels:", u.groupby("dec_level")["sub"].sum().to_dict(), "| pc:", u.groupby("dec_pc")["sub"].sum().to_dict())
s = af[af.country_of_asylum_iso=="SWE"]; print("SWE Afghans: pooled", round(s.pos.sum()/s["sub"].sum(),3), "| by level:", s.groupby("dec_level").apply(lambda g: (int(g["sub"].sum()), round(g.pos.sum()/g["sub"].sum(),3))).to_dict(), "| by year FI:", s[s.dec_level=="FI"].groupby("year").apply(lambda g: round(g.pos.sum()/max(g["sub"].sum(),1),2)).to_dict())
print("USA dec levels all years:", dec[dec.country_of_asylum_iso=="USA"].groupby("dec_level").dec_total.sum().to_dict()); print("DEU dec levels 2015+:", d15[d15.country_of_asylum_iso=="DEU"].groupby("dec_level").dec_total.sum().to_dict())
# same nationality, same year, FI-type: spread across countries (is fragility general?)
x = dec[(dec.year.between(2015,2024))&dec.dec_level.isin(["FI","NA","FA","IN","EO","TA"])].groupby(["country_of_origin","year","country_of_asylum"])[["pos","sub"]].sum().query("sub>=500")
x["rate"]=x.pos/x["sub"]; sp = x.groupby(["country_of_origin","year"]).rate.agg(["count","min","max","std"]).query("count>=5")
print("same origin & same year, FI-type levels, asylum countries with >=500 decisions: n origin-years", len(sp), "| median range (max-min):", round((sp["max"]-sp["min"]).median(),2), "| median sd:", round(sp["std"].median(),2))
print(sp.loc[[i for i in [("Afghanistan",2016),("Afghanistan",2019),("Afghanistan",2023),("Iraq",2016),("Syrian Arab Rep.",2016),("Eritrea",2016),("Venezuela (Bolivarian Republic of)",2019),("Türkiye",2023)] if i in sp.index]].round(2))
