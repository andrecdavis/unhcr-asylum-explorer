"""Rebuild the GED country-year panel from the raw events, verify the ISO3 join against
UNHCR origin codes, and write an extended panel (events, civilian deaths, deaths by violence type)."""
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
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
con = pd.read_csv(OUT + "conflict_country_year.csv", keep_default_na=False)
ged = pd.read_csv("GEDEvent_v25_1.csv", usecols=["year","type_of_violence","country","country_id","best","high","low","deaths_civilians","side_a","side_b","conflict_name"], keep_default_na=False)
print("GED rows", len(ged), "best sum", ged.best.sum(), "years", ged.year.min(), ged.year.max())
print("con: rows", len(con), "deaths", con.deaths_best.sum(), "iso3 blank:", (con.iso3=="").sum(), "dup iso-year:", con.duplicated(["iso3","year"]).sum())
# GED country name -> ISO3 mapping from 04_conflict.py
mp = con.drop_duplicates("country")[["country","country_id","iso3"]].sort_values("country")
print("GED countries:", ged.country.nunique(), "| mapped in con:", mp.country.nunique())
print(mp.to_string(index=False))
# which iso3 in con are not in UNHCR origin ISO codes
oiso = set(app.country_of_origin_iso)
miss = mp[~mp.iso3.isin(oiso)]
print("\ncon iso3 not present among UNHCR origin ISO codes:\n", miss)
print("\nUNHCR origin names for key codes:")
nm = app.drop_duplicates("country_of_origin_iso").set_index("country_of_origin_iso").country_of_origin
for k in ["SYR","COD","MMR","YEM","SSD","SDN","PSE","ISR","SRB","XKX","RUS","COG","CIV","BIH","TUR","IRN","LAO","TZA","KOR","PRK","MKD","SWZ","CPV","TLS","VNM","MDA","BOL","VEN","CZE","GBR","USA","UNK","XXA","STA","TIB"]:
    print(k, "->", nm.get(k), "| in con:", k in set(con.iso3), "| con deaths 2006-24:", con[(con.iso3==k)&(con.year.between(2006,2024))].deaths_best.sum())
print("\nUNHCR origin codes w/ nonstandard look:", sorted(c for c in oiso if c not in set(pd.read_csv('gnwo_to_iso_codes.csv',keep_default_na=False)['alpha-3'])))
# compare con totals with my own aggregation by GED country name
mine = ged.groupby(["country","year"]).best.sum().reset_index()
chk = mine.merge(con, on=["country","year"], how="outer", indicator=True)
print("\nmerge indicator:", chk._merge.value_counts().to_dict(), "max abs diff:", (chk.best-chk.deaths_best).abs().max())
# extended panel
ged["iso3"] = ged.country.map(dict(zip(mp.country, mp.iso3)))
g = ged.groupby(["iso3","year"]).agg(deaths=("best","sum"), high=("high","sum"), civ=("deaths_civilians","sum"), events=("best","size"),
     d_state=("best", lambda s: s[ged.loc[s.index,"type_of_violence"]==1].sum()),
     d_nonstate=("best", lambda s: s[ged.loc[s.index,"type_of_violence"]==2].sum()),
     d_onesided=("best", lambda s: s[ged.loc[s.index,"type_of_violence"]==3].sum())).reset_index()
g.to_csv(OUT+"06_ged_panel_extended.csv", index=False)
print("\nextended panel rows", len(g))
print(g[g.iso3.isin(["SYR","MEX","ERI","HND","SLV","GTM","VEN","BRA","COL","HTI"]) & g.year.between(2006,2024)].groupby("iso3")[["deaths","civ","events","d_state","d_nonstate","d_onesided"]].sum())
# Syria 2011-2013
print(g[(g.iso3=="SYR")&g.year.between(2010,2016)])
