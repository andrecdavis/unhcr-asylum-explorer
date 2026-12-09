"""README figures: regenerate images/*.png from the raw CSVs and the tables in outputs/.

Neutral style: white background, #222 text, Okabe-Ito palette, minimal grid.
Run after scripts 01-09.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("UNHCR_DATA_DIR", REPO.parent))  # folder holding the raw CSVs
OUT = REPO / "outputs"
IMG = REPO / "images"
IMG.mkdir(exist_ok=True)

INK, MUTED, GRID = "#222222", "#555555", "#E6E6E6"
BLUE, GRAY, ORANGE, GREEN, VERMILION, SKY = "#0072B2", "#A0A4A8", "#E69F00", "#009E73", "#D55E00", "#56B4E9"


def style():
    plt.rcdefaults()
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold",
        "axes.titlepad": 12, "axes.titlelocation": "left", "axes.labelsize": 11, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.edgecolor": "#BDBDBD", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", f"images/{name}")


def load(name):
    df = pd.read_csv(DATA / name, keep_default_na=False)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    for c in df.select_dtypes("object"):
        df[c] = df[c].str.strip()
    return df


millions = mtick.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v else "0")

app = load("asylum_applications_1951_2025.csv")
new = app[(app.application_type == "N") & app.year.between(2006, 2024)]
con = pd.read_csv(OUT / "conflict_country_year.csv", keep_default_na=False)

# 1. New applications per year, USA vs rest of world -------------------------------------
style()
y = new.assign(dest=np.where(new.country_of_asylum_iso == "USA", "United States", "Rest of world")) \
       .pivot_table(index="year", columns="dest", values="applied", aggfunc="sum")
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.bar(y.index, y["Rest of world"], color=BLUE, label="Rest of world", width=0.75)
ax.bar(y.index, y["United States"], bottom=y["Rest of world"], color=ORANGE, label="United States", width=0.75)
ax.yaxis.set_major_formatter(millions)
ax.set_xticks(range(2006, 2025, 2))
ax.set_title("New asylum applications per year, 2006-2024")
ax.set_ylabel("New applications (type N)")
ax.legend(loc="upper left")
ax.grid(False)
ax.grid(True, axis="y")
save(fig, "01_new_applications_by_year.png")

# 2. Origins: applications vs conflict deaths ---------------------------------------------
style()
o = new[~new.country_of_origin_iso.isin(["UNK", "XXA"])].groupby(["country_of_origin_iso"]).agg(
    apps=("applied", "sum"), name=("country_of_origin", "first"))
deaths = con[con.year.between(2006, 2024)].groupby("iso3").deaths_best.sum()
o["deaths"] = o.index.map(deaths).fillna(0)
top = o.nlargest(40, "apps").copy()
war = top.deaths >= 1000
fig, ax = plt.subplots(figsize=(9, 5.4))
x = top.deaths + 10  # +10 so zero-death origins sit on the log axis
ax.scatter(x[war], top.apps[war], s=60, color=VERMILION, label="1,000+ conflict deaths, 2006-24", zorder=3)
ax.scatter(x[~war], top.apps[~war], s=60, color=BLUE, label="Fewer than 1,000 conflict deaths", zorder=3)
ax.set_xscale("log")
ax.yaxis.set_major_formatter(millions)
short = {"VEN": "Venezuela", "SYR": "Syria", "AFG": "Afghanistan", "IRQ": "Iraq", "UKR": "Ukraine", "ETH": "Ethiopia",
         "ERI": "Eritrea", "NIC": "Nicaragua", "CUB": "Cuba", "HND": "Honduras", "ZWE": "Zimbabwe", "COD": "DR Congo",
         "SDN": "Sudan", "SOM": "Somalia", "CHN": "China"}
nudge = {"CUB": (6, -12), "NIC": (6, 4), "SOM": (-8, 6), "COD": (6, -12)}
for iso, lab in short.items():
    if iso in top.index:
        dx, dy = nudge.get(iso, (6, 4))
        ax.annotate(lab, (x[iso], top.apps[iso]), xytext=(dx, dy), textcoords="offset points", fontsize=9, color=MUTED,
                    ha="right" if dx < 0 else "left")
ax.set_xlabel("UCDP conflict deaths in the origin country, 2006-2024 (log scale, +10)")
ax.set_ylabel("New asylum applications, 2006-2024")
ax.set_title("Top 40 origins: applications vs recorded conflict deaths")
ax.legend(loc="upper left")
save(fig, "02_origins_apps_vs_deaths.png")

# 3. Forecast comparison ------------------------------------------------------------------
style()
f = pd.read_csv(OUT / "05_forecast_comparison.csv")
labels = {"random walk (apps_t-1)": "Last year's count\n(random walk)", "AR: app lags 1-2": "Lags of applications\n(AR 2)",
          "conflict only: deaths t, t-1, t-2": "Conflict deaths\nonly",
          "AR + lagged deaths (t-1,t-2) [forecastable]": "AR 2 + lagged\nconflict deaths",
          "AR + same-year deaths [not a forecast]": "AR 2 + same-year\ndeaths (not a forecast)"}
f["label"] = f.model.map(labels)
cols = [GRAY, BLUE, VERMILION, BLUE, GRAY]
fig, ax = plt.subplots(figsize=(9, 4.4))
bars = ax.barh(f.label[::-1], f.R2_log[::-1], color=cols[::-1], height=0.6)
for b, v in zip(bars, f.R2_log[::-1]):
    ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=10)
ax.set_xlim(0, 1.08)
ax.set_xlabel("Out-of-sample R² (log applications), test years 2020-2024")
ax.set_title("Adding conflict does not improve the forecast")
ax.grid(False)
ax.grid(True, axis="x")
save(fig, "03_forecast_comparison.png")

# 4. Stock growth vs applications ---------------------------------------------------------
style()
s = pd.read_csv(OUT / "08_stock_change_vs_apps.csv")
pick = [("UKR", "2021->2022", "Ukraine 2022"), ("SYR", "2010->2015", "Syria 2011-15"), ("SSD", "2012->2017", "South Sudan 2013-17"),
        ("VEN", "2014->2019", "Venezuela 2015-19"), ("NIC", "2017->2023", "Nicaragua 2018-23")]
rows = [s[(s.origin == a) & (s.period == b)].iloc[0] for a, b, _ in pick]
lab = [p[2] for p in pick]
stock = [max(r.d_refugee_plus_OIP, 0) for r in rows]
apps_ = [r.new_apps_in_period for r in rows]
yy = np.arange(len(lab))
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.barh(yy + 0.2, stock, height=0.38, color=VERMILION, label="Rise in refugees abroad (stock)")
ax.barh(yy - 0.2, apps_, height=0.38, color=BLUE, label="New asylum applications (flow)")
ax.set_yticks(yy, lab)
ax.invert_yaxis()
ax.xaxis.set_major_formatter(millions)
ax.set_title("Growth in refugees abroad vs new asylum applications")
ax.legend(loc="lower right")
ax.grid(False)
ax.grid(True, axis="x")
save(fig, "04_stock_vs_applications.png")

# 5. Protection rate and closures over time -----------------------------------------------
style()
g = pd.read_csv(OUT / "02_global_by_year.csv")
g = g[g.Year <= 2024]
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.plot(g.Year, g.protection_rate, color=BLUE, lw=2.4, marker="o", ms=4, label="Protection rate (of substantive decisions)")
ax.plot(g.Year, g.recognition_rate, color=SKY, lw=2, label="Refugee status only")
ax.plot(g.Year, g.closed_share, color=GRAY, lw=2, ls="--", label="Closed without a ruling (of all decisions)")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
ax.set_ylim(0, 0.7)
ax.set_title("Asylum decisions worldwide, 2000-2024")
ax.legend(loc="upper left", fontsize=9.5)
save(fig, "05_decision_rates_by_year.png")

# 6. Actual vs expected protection rate by destination ------------------------------------
style()
c = pd.read_csv(OUT / "05_asylum_country_actual_vs_expected.csv")
short_c = {"United States of America": "USA", "United Kingdom of Great Britain and Northern Ireland": "UK",
           "Netherlands (Kingdom of the)": "Netherlands", "Russian Federation": "Russia"}
c["lab"] = c.country_of_asylum.replace(short_c)
fig, ax = plt.subplots(figsize=(7.6, 6.4))
ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
ax.text(0.97, 0.93, "actual = expected", rotation=40, color=MUTED, fontsize=9, ha="right")
gap = c.actual - c.expected_from_origin_mix
ax.scatter(c.expected_from_origin_mix, c.actual, s=np.sqrt(c["sub"]) / 4, alpha=0.85,
           color=np.where(gap > 0.15, GREEN, np.where(gap < -0.15, VERMILION, BLUE)), zorder=3)
for _, r in c.iterrows():
    if abs(r.actual - r.expected_from_origin_mix) > 0.15 or r.lab in ("Germany", "France", "USA"):
        ax.annotate(r.lab, (r.expected_from_origin_mix, r.actual), xytext=(6, 3), textcoords="offset points", fontsize=9, color=MUTED)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
for a in (ax.xaxis, ax.yaxis):
    a.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Expected rate from origin mix (leave-one-country-out)")
ax.set_ylabel("Actual protection rate, 2015-2025")
ax.set_title("Grant rates vs what the origin mix predicts")
save(fig, "06_actual_vs_expected_protection.png")
