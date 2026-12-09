#!/usr/bin/env python3
"""Build app/index.html: a self-contained UNHCR Asylum Explorer.

Reads the raw CSVs in the data folder (keep_default_na=False, whitespace stripped),
the ready tables in outputs/ and the caveat bullets in reports/findings.md. Writes one HTML file with all aggregates
embedded as a JSON block, so it opens from file:// with no fetch calls.
Only external script: Chart.js 4.4.1 from cdnjs.

Run: python scripts/10_build_app.py
"""
import html
import json
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.environ.get("UNHCR_DATA_DIR", os.path.dirname(REPO))  # folder holding the raw CSVs
OUT_DIR = os.path.join(REPO, "app")
OUT_FILE = os.path.join(OUT_DIR, "index.html")
FINDINGS = os.path.join(REPO, "reports", "findings.md")
CONFLICT = os.path.join(REPO, "outputs", "conflict_country_year.csv")
FORECAST = os.path.join(REPO, "outputs", "05_forecast_comparison.csv")

YEARS = list(range(2006, 2025))     # applications plotted 2006-2024 (2025 incomplete, not plotted)
DEC_YEARS = list(range(2000, 2025))
EXCLUDED_ORIGINS = {"UNK", "XXA"}   # unknown / non-country origin codes
USA = "USA"


def load(path):
    """Read a raw CSV: keep literal "NA" codes, strip strings."""
    df = pd.read_csv(os.path.join(ROOT, path), keep_default_na=False)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    for c in df.select_dtypes("object"):
        df[c] = df[c].str.strip()
    return df


def r(x, nd=6):
    return round(float(x), nd)


def by_year(series, years):
    return [int(series.get(y, 0)) for y in years]


# ---------------------------------------------------------------- applications
app = load("asylum_applications_1951_2025.csv")
app = app[app["year"] >= 2006]
new = app[app["application_type"] == "N"]
app_c = app[app["year"] <= 2024]
new_c = new[new["year"] <= 2024]
not_usa = lambda d: d[d["country_of_asylum_iso"] != USA]

overview = {
    "years": YEARS,
    "all": by_year(app_c.groupby("year")["applied"].sum(), YEARS),
    "new": by_year(new_c.groupby("year")["applied"].sum(), YEARS),
    "all_exusa": by_year(not_usa(app_c).groupby("year")["applied"].sum(), YEARS),
    "new_exusa": by_year(not_usa(new_c).groupby("year")["applied"].sum(), YEARS),
}

new_y = new.groupby("year")["applied"].sum()
new_ex_y = not_usa(new).groupby("year")["applied"].sum()
base = (new_y[2008] + new_y[2009]) / 2
growth = new_y[2023] / base
growth_ex = new_ex_y[2023] / ((new_ex_y[2008] + new_ex_y[2009]) / 2)
peak_year = int(new_y.loc[2006:2024].idxmax())

a24, a25 = app[app["year"] == 2024], app[app["year"] == 2025]
c24, c25 = set(a24["country_of_asylum_iso"]), set(a25["country_of_asylum_iso"])
missing_2025 = sorted(c24 - c25)
both = c24 & c25
ratio_2025 = (a25[a25["country_of_asylum_iso"].isin(both)]["applied"].sum()
              / a24[a24["country_of_asylum_iso"].isin(both)]["applied"].sum())

# ---------------------------------------------------------------- origins
con = load(CONFLICT)
con_g = con.groupby(["iso3", "year"])["deaths_best"].sum()
deaths = {k: float(v) for k, v in con_g.items()}

nn = new[new["year"].between(2006, 2024) & ~new["country_of_origin_iso"].isin(EXCLUDED_ORIGINS)]
tot_o = nn.groupby("country_of_origin_iso")["applied"].sum().sort_values(ascending=False)
name_o = nn.groupby("country_of_origin_iso")["country_of_origin"].first()
per_oy = nn.groupby(["country_of_origin_iso", "year"])["applied"].sum().to_dict()
od = (nn.groupby(["country_of_origin_iso", "country_of_asylum_iso"])
      .agg(name=("country_of_asylum", "first"), apps=("applied", "sum")).reset_index())

origins = []
for iso in list(tot_o.index[:40]):
    total = int(tot_o[iso])
    dest = od[od["country_of_origin_iso"] == iso].nlargest(5, "apps")
    origins.append({
        "iso": iso,
        "name": name_o[iso],
        "total": total,
        "apps": [int(per_oy.get((iso, y), 0)) for y in YEARS],
        "deaths": [round(deaths.get((iso, y), 0.0)) for y in YEARS],
        "dest": [{"name": row["name"], "apps": int(row["apps"]), "share": r(row["apps"] / total, 4)}
                 for _, row in dest.iterrows()],
    })

oy = nn.groupby(["country_of_origin_iso", "year"])["applied"].sum().reset_index()
oy["deaths"] = [deaths.get((i, int(y)), 0.0) for i, y in zip(oy["country_of_origin_iso"], oy["year"])]
zero_share = oy.loc[oy["deaths"] == 0, "applied"].sum() / oy["applied"].sum()

# ---------------------------------------------------------------- decisions
dec = load("asylum_decisions_1951_2025.csv")
dec["pos"] = dec["dec_recognized"] + dec["dec_other"]
dec["sub"] = dec["pos"] + dec["dec_rejected"]

dg = dec[dec["year"].between(2000, 2024)].groupby("year")[["pos", "sub", "dec_closed", "dec_total"]].sum()
dec_prot = [r(dg.loc[y, "pos"] / dg.loc[y, "sub"], 4) for y in DEC_YEARS]
dec_closed = [r(dg.loc[y, "dec_closed"] / dg.loc[y, "dec_total"], 4) for y in DEC_YEARS]

dp = dec[dec["year"].between(2000, 2025)]
prot_all = dp["pos"].sum() / dp["sub"].sum()
closed_all = dp["dec_closed"].sum() / dp["dec_total"].sum()
recog_share = dp["dec_recognized"].sum() / dp["sub"].sum()

# Leave-one-out expected protection rate: each origin's rate is computed from all
# OTHER asylum countries (2015+, all decision levels); countries with >=100k substantive decisions.
d15 = dec[dec["year"] >= 2015]
p2 = d15.groupby(["country_of_asylum_iso", "country_of_origin_iso"])[["pos", "sub"]].sum().reset_index()
o_tot = p2.groupby("country_of_origin_iso")[["pos", "sub"]].sum()
c_tot = p2.groupby("country_of_asylum_iso")[["pos", "sub"]].sum()
asy_name = d15.groupby("country_of_asylum_iso")["country_of_asylum"].first()

scatter = []
for c in c_tot.index[c_tot["sub"] >= 100000]:
    pc = p2[p2["country_of_asylum_iso"] == c].set_index("country_of_origin_iso")
    o_pos = o_tot["pos"].reindex(pc.index) - pc["pos"]
    o_sub = o_tot["sub"].reindex(pc.index) - pc["sub"]
    ok = o_sub > 0
    rate = o_pos[ok] / o_sub[ok]
    w = pc["sub"][ok]
    expected = float((w * rate).sum() / w.sum())
    actual = float(c_tot.loc[c, "pos"] / c_tot.loc[c, "sub"])
    scatter.append({"iso": c, "name": asy_name[c], "sub": int(c_tot.loc[c, "sub"]),
                    "actual": r(actual, 4), "expected": r(expected, 4), "gap": r(actual - expected, 4)})

loo_corr = float(np.corrcoef([s["actual"] for s in scatter], [s["expected"] for s in scatter])[0, 1])

# ---------------------------------------------------------------- forecast
fc = load(FORECAST)
forecast = [{"model": row["model"], "r2": r(row["r2_log"], 3), "mae": r(row["mae_persons"], 0)}
            for _, row in fc.iterrows()]

# ---------------------------------------------------------------- caveats (parsed from findings.md)
with open(FINDINGS, encoding="utf-8") as fh:
    lines = fh.read().splitlines()


def bullets_under(heading):
    out, inside = [], False
    for ln in lines:
        if ln.startswith("## "):
            inside = ln[3:].strip().startswith(heading)
            continue
        if inside and ln.startswith("- "):
            out.append(ln[2:].strip())
    return out


def md(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


read_bullets = bullets_under("How to read the files")
not_est = bullets_under("Not established")
assert read_bullets and not_est, "findings.md layout changed"

stats = {
    "growth": r(growth, 2), "growth_exusa": r(growth_ex, 2),
    "base_2008_09": int(round(base)), "new_2023": int(new_y[2023]), "peak_year": peak_year,
    "protection_all": r(prot_all, 4), "closed_all": r(closed_all, 4), "recognised_share": r(recog_share, 4),
    "incomplete_missing": len(missing_2025), "incomplete_usa": USA in missing_2025,
    "incomplete_ratio": r(ratio_2025, 3),
    "zero_death_share": r(zero_share, 4), "loo_corr": r(loo_corr, 3), "loo_n": len(scatter),
}

DATA = {
    "overview": overview,
    "origins": origins,
    "decisions": {"years": DEC_YEARS, "protection": dec_prot, "closed": dec_closed},
    "scatter": scatter,
    "forecast": forecast,
    "stats": stats,
    "caveats": {"read": [md(x) for x in read_bullets],
                "notest": [md(x) for x in not_est]},
}


def embed(obj):
    s = json.dumps(obj, ensure_ascii=True, separators=(",", ":"))
    return s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>UNHCR Asylum Explorer</title>
<meta name="description" content="Results of a UNHCR asylum data exploration: applications, origins, decisions, forecasts and caveats.">
<style>
:root{
  --bg:#f6f6f4; --panel:#ffffff; --text:#1c1c1e; --muted:#5f6368; --line:#dcdcd8; --grid:#ebebe7;
  --accent:#1f5f8b; --accent2:#b5562f; --grey:#9a9a96; --warn:#7a5a00;
  color-scheme:light;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --bg:#131416; --panel:#1c1e21; --text:#e9e9e7; --muted:#a3a7ad; --line:#2d3035; --grid:#2a2d31;
    --accent:#7db7e4; --accent2:#eb9a78; --grey:#7b8087; --warn:#e2c46b;
    color-scheme:dark;
  }
}
:root[data-theme="dark"]{
  --bg:#131416; --panel:#1c1e21; --text:#e9e9e7; --muted:#a3a7ad; --line:#2d3035; --grid:#2a2d31;
  --accent:#7db7e4; --accent2:#eb9a78; --grey:#7b8087; --warn:#e2c46b;
  color-scheme:dark;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;line-height:1.5;-webkit-text-size-adjust:100%;overflow-x:hidden}
.wrap{max-width:960px;margin:0 auto;padding:16px}
h1{font-size:1.5rem;margin:8px 0 4px}
h2{font-size:1.05rem;margin:22px 0 6px}
.sub{color:var(--muted);margin:0 0 12px;font-size:.92rem}
nav{display:flex;flex-wrap:wrap;gap:2px;border-bottom:1px solid var(--line);margin-bottom:8px}
nav button{background:none;border:0;border-bottom:2px solid transparent;color:var(--muted);font:inherit;font-size:.95rem;padding:8px 10px;cursor:pointer;margin-bottom:-1px}
nav button[aria-selected="true"]{color:var(--text);border-bottom-color:var(--accent);font-weight:600}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.panel{display:none}
.panel.active{display:block}
.takeaway{font-size:1.05rem;margin:10px 0 6px}
.note{color:var(--muted);font-size:.88rem;margin:8px 0 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px;margin-top:12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:12px}
.tiles .card{margin-top:0}
.tile .v{font-size:1.6rem;font-weight:600;font-variant-numeric:tabular-nums;line-height:1.2}
.tile .l{font-size:.9rem}
.tile .s{font-size:.8rem;color:var(--muted)}
.chart{position:relative;height:320px;width:100%}
.chart.short{height:300px}
.controls{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:4px 0 6px}
.controls label{font-size:.93rem;display:inline-flex;gap:6px;align-items:center}
select{font:inherit;font-size:.95rem;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--text);max-width:100%}
.tablewrap{overflow-x:auto;margin-top:10px}
table{width:100%;border-collapse:collapse;font-size:.9rem}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
ul{padding-left:20px;margin:6px 0}
li{margin:6px 0}
code{font-size:.9em}
.warn{color:var(--warn)}
footer{color:var(--muted);font-size:.8rem;margin:26px 0 8px}
@media (max-width:600px){.chart{height:280px}.chart.short{height:300px}}
</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>UNHCR Asylum Explorer</h1>
  <p class="sub">Results of an exploration of UNHCR asylum data (see reports/findings.md). Applications and decisions 2000-2025; conflict deaths from UCDP GED, 1989-2024.</p>
</header>

<nav role="tablist" aria-label="Sections">
  <button role="tab" data-tab="overview" aria-selected="true">Overview</button>
  <button role="tab" data-tab="origins" aria-selected="false">Origins</button>
  <button role="tab" data-tab="decisions" aria-selected="false">Decisions</button>
  <button role="tab" data-tab="forecast" aria-selected="false">Forecast</button>
  <button role="tab" data-tab="caveats" aria-selected="false">Caveats</button>
</nav>

<!-- 1. OVERVIEW -->
<section class="panel active" id="p-overview" role="tabpanel">
  <p class="takeaway">New applications rose about 4.7x from 2008-09 to the 2023 peak (0.76M to 3.54M), 3.3x excluding the USA, which supplied 41% of the increase.</p>
  <div class="tiles" id="tiles"></div>
  <div class="card">
    <div class="controls" role="radiogroup" aria-label="Series">
      <label><input type="radio" name="ov-type" value="all"> All rows</label>
      <label><input type="radio" name="ov-type" value="new" checked> New only (application type N)</label>
      <label><input type="checkbox" id="ov-usa" checked> Include USA</label>
    </div>
    <div class="chart"><canvas id="ov-chart" role="img" aria-label="Asylum applications per year, 2006 to 2024"></canvas></div>
    <p class="note" id="ov-note"></p>
  </div>
</section>

<!-- 2. ORIGINS -->
<section class="panel" id="p-origins" role="tabpanel">
  <p class="takeaway">A third to a half of new claims come from origins without active war, and that share has not risen. Venezuela ties Syria as the largest origin (about 2.03M each, 2006-24).</p>
  <div class="card">
    <div class="controls">
      <label>Origin country <select id="or-select" aria-label="Origin country"></select></label>
    </div>
    <div class="chart"><canvas id="or-chart" role="img" aria-label="New applications and conflict deaths by year for the chosen origin"></canvas></div>
    <p class="note" id="or-note"></p>
    <div class="tablewrap"><table id="or-table"></table></div>
  </div>
  <p class="note" id="or-share"></p>
</section>

<!-- 3. DECISIONS -->
<section class="panel" id="p-decisions" role="tabpanel">
  <p class="takeaway">About half of substantive decisions grant protection, and the rate has risen. 2000-2025: 31% closed without a ruling; of the rest, 32.9% refugee status and 46.5% any protection.</p>
  <div class="card">
    <div class="chart"><canvas id="dec-chart" role="img" aria-label="Protection rate and closed share by year, 2000 to 2024"></canvas></div>
    <p class="note">Protection rate = (recognised + other) / (recognised + other + rejected), all decision levels. Closed share = closed / all decisions.</p>
  </div>

  <h2>Expected vs actual protection rate, asylum countries 2015-2025</h2>
  <p class="takeaway" style="font-size:.98rem">Who applies explains about a third of the destination differences in grant rates, not most of them.</p>
  <div class="card">
    <div class="chart"><canvas id="sc-chart" role="img" aria-label="Scatter of expected against actual protection rate by asylum country"></canvas></div>
    <p class="note" id="sc-note"></p>
    <div class="tablewrap"><table id="gap-table"></table></div>
  </div>
</section>

<!-- 4. FORECAST -->
<section class="panel" id="p-forecast" role="tabpanel">
  <p class="takeaway">Conflict is related to applications but does not improve a forecast.</p>
  <p class="note" style="font-size:.95rem;color:var(--text);margin-top:4px">Conflict deaths are related to asylum applications, but adding them does not improve the forecast. Out of sample (train 2008-19, test 2020-24), a random walk scores R² 0.904 and adding conflict gives 0.911.</p>
  <div class="card">
    <div class="controls" role="radiogroup" aria-label="Metric">
      <label><input type="radio" name="fc-metric" value="r2" checked> Out-of-time R² (log scale)</label>
      <label><input type="radio" name="fc-metric" value="mae"> MAE in persons</label>
    </div>
    <div class="chart"><canvas id="fc-chart" role="img" aria-label="Forecast model comparison"></canvas></div>
    <p class="note">Grey bars are models marked "not a forecast": they use same-year conflict deaths, which are not known in advance. Limits: the random walk itself is poor (45% persons-weighted error), and violence outside UCDP's definition (homicide, repression) was not tested.</p>
  </div>
</section>

<!-- 5. CAVEATS -->
<section class="panel" id="p-caveats" role="tabpanel">
  <p class="takeaway">Read these limits before using any number in this app.</p>
  <h2>How to read the files</h2>
  <ul id="cv-read"></ul>
  <h2>Not established</h2>
  <ul id="cv-notest"></ul>
</section>

<footer>Built by scripts/10_build_app.py from the UNHCR and UCDP CSVs and outputs/. Charts: Chart.js 4.4.1.</footer>
</div>

<script id="app-data" type="application/json">__DATA__</script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script>
(function () {
  'use strict';
  var DATA = JSON.parse(document.getElementById('app-data').textContent);
  var S = DATA.stats;
  var C = {};
  var current = 'overview';

  function fmtN(n) { return Number(n).toLocaleString('en-US', { maximumFractionDigits: 0 }); }
  function fmtP(x, d) { return (100 * x).toFixed(d === undefined ? 1 : d) + '%'; }
  function fmtF(x, d) { return Number(x).toFixed(d); }
  function signPts(g) { return (g >= 0 ? '+' : '') + (100 * g).toFixed(1); }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }
  function pal() {
    return { text: css('--text'), muted: css('--muted'), grid: css('--grid'),
             accent: css('--accent'), accent2: css('--accent2'), grey: css('--grey') };
  }
  function setChart(key, id, cfg) {
    if (typeof Chart === 'undefined') return;
    if (C[key]) { C[key].destroy(); }
    C[key] = new Chart(document.getElementById(id), cfg);
  }
  function xAxis(p, extra) {
    return Object.assign({ ticks: { color: p.muted, autoSkip: true, maxRotation: 0 },
                           grid: { color: p.grid }, border: { color: p.grid } }, extra || {});
  }
  function yAxis(p, extra) {
    return Object.assign({ ticks: { color: p.muted }, grid: { color: p.grid }, border: { color: p.grid } }, extra || {});
  }
  function legend(p) { return { labels: { color: p.text, boxWidth: 12 } }; }

  // ---------- tiles and static text
  function renderTiles() {
    var t = [
      [S.growth.toFixed(1) + 'x', 'New applications, 2008-09 average to 2023',
       S.growth_exusa.toFixed(1) + 'x excluding the USA'],
      [fmtP(S.protection_all), 'Protection rate, substantive decisions 2000-2025',
       'Refugee status or other protection'],
      [fmtP(S.closed_all), 'Decisions closed without a ruling, 2000-2025', 'Share of all decisions'],
      ['2025', 'Incomplete year, excluded from trends',
       S.incomplete_missing + ' of 2024 reporting countries missing' + (S.incomplete_usa ? ', incl. USA' : '')]
    ];
    document.getElementById('tiles').innerHTML = t.map(function (x) {
      return '<div class="card tile"><div class="v">' + x[0] + '</div><div class="l">' + x[1] +
             '</div><div class="s">' + x[2] + '</div></div>';
    }).join('');
  }

  // ---------- 1. overview
  function renderOverview() {
    var p = pal(), o = DATA.overview;
    var type = document.querySelector('input[name="ov-type"]:checked').value;
    var usa = document.getElementById('ov-usa').checked;
    var key = (type === 'new' ? 'new' : 'all') + (usa ? '' : '_exusa');
    var label = (type === 'new' ? 'New applications (type N)' : 'All rows') + (usa ? '' : ', excluding USA');
    setChart('ov', 'ov-chart', {
      type: 'line',
      data: { labels: o.years, datasets: [{ label: label, data: o[key], borderColor: p.accent,
              backgroundColor: p.accent, pointRadius: 3, borderWidth: 2, tension: 0.15 }] },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: 'index', intersect: false },
        plugins: { legend: legend(p), tooltip: { callbacks: { label: function (c) { return c.dataset.label + ': ' + fmtN(c.parsed.y); } } } },
        scales: {
          x: xAxis(p),
          y: yAxis(p, { beginAtZero: true, ticks: { color: p.muted, callback: function (v) { return fmtN(v); } } })
        }
      }
    });
    document.getElementById('ov-note').textContent =
      '2025 is not plotted: the file is incomplete. ' + S.incomplete_missing + ' of the 2024 reporting countries are missing' +
      (S.incomplete_usa ? ', including the USA' : '') + '. New applications (type N) are only valid from 2006.';
  }

  // ---------- 2. origins
  function renderOrigins() {
    var p = pal();
    var sel = document.getElementById('or-select');
    var o = DATA.origins.filter(function (x) { return x.iso === sel.value; })[0];
    setChart('or', 'or-chart', {
      type: 'bar',
      data: {
        labels: DATA.overview.years,
        datasets: [
          { type: 'bar', label: 'New applications (left axis)', data: o.apps, backgroundColor: p.accent,
            yAxisID: 'y', order: 2 },
          { type: 'line', label: 'Conflict deaths, best estimate (right axis)', data: o.deaths,
            borderColor: p.accent2, backgroundColor: p.accent2, yAxisID: 'y1', pointRadius: 2,
            borderWidth: 2, tension: 0.15, order: 1 }
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: 'index', intersect: false },
        plugins: { legend: legend(p), tooltip: { callbacks: { label: function (c) { return c.dataset.label + ': ' + fmtN(c.parsed.y); } } } },
        scales: {
          x: xAxis(p),
          y: yAxis(p, { beginAtZero: true, position: 'left', ticks: { color: p.muted, callback: function (v) { return fmtN(v); } } }),
          y1: yAxis(p, { beginAtZero: true, position: 'right', grid: { drawOnChartArea: false },
                         ticks: { color: p.muted, callback: function (v) { return fmtN(v); } } })
        }
      }
    });
    document.getElementById('or-note').textContent = o.name + ': ' + fmtN(o.total) +
      ' new applications, 2006-2024. Bars: new applications per year. Line: conflict deaths per year (UCDP GED best estimate, 0 where no deaths are recorded).';
    document.getElementById('or-table').innerHTML =
      '<thead><tr><th>Top 5 destinations (2006-2024)</th><th class="n">New applications</th><th class="n">Share of origin total</th></tr></thead><tbody>' +
      o.dest.map(function (d) {
        return '<tr><td>' + esc(d.name) + '</td><td class="n">' + fmtN(d.apps) + '</td><td class="n">' + fmtP(d.share) + '</td></tr>';
      }).join('') + '</tbody>';
    document.getElementById('or-share').textContent =
      'Across all origins, ' + fmtP(S.zero_death_share) + ' of new applications (2006-2024) come from origin-years with zero recorded conflict deaths.';
  }

  // ---------- 3. decisions
  function renderDecisions() {
    var p = pal(), d = DATA.decisions;
    setChart('dec', 'dec-chart', {
      type: 'line',
      data: {
        labels: d.years,
        datasets: [
          { label: 'Protection rate', data: d.protection, borderColor: p.accent, backgroundColor: p.accent, pointRadius: 2, borderWidth: 2, tension: 0.15 },
          { label: 'Closed share', data: d.closed, borderColor: p.accent2, backgroundColor: p.accent2, pointRadius: 2, borderWidth: 2, tension: 0.15 }
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: 'index', intersect: false },
        plugins: { legend: legend(p), tooltip: { callbacks: { label: function (c) { return c.dataset.label + ': ' + fmtP(c.parsed.y); } } } },
        scales: {
          x: xAxis(p),
          y: yAxis(p, { min: 0, max: 1, ticks: { color: p.muted, callback: function (v) { return fmtP(v, 0); } } })
        }
      }
    });

    var sc = DATA.scatter;
    var vals = [];
    sc.forEach(function (s) { vals.push(s.expected, s.actual); });
    var lo = Math.max(0, Math.floor((Math.min.apply(null, vals) - 0.02) * 20) / 20);
    var hi = Math.min(1, Math.ceil((Math.max.apply(null, vals) + 0.02) * 20) / 20);
    setChart('sc', 'sc-chart', {
      type: 'scatter',
      data: {
        datasets: [
          { label: 'Asylum countries', data: sc.map(function (s) { return { x: s.expected, y: s.actual, name: s.name, gap: s.gap }; }),
            backgroundColor: p.accent, borderColor: p.accent, pointRadius: 5, pointHoverRadius: 7 },
          { type: 'line', label: 'Actual = expected', data: [{ x: lo, y: lo }, { x: hi, y: hi }],
            borderColor: p.muted, borderDash: [6, 4], borderWidth: 1.5, pointRadius: 0, fill: false }
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        plugins: {
          legend: legend(p),
          tooltip: { callbacks: { label: function (c) {
            var r = c.raw;
            if (!r.name) { return c.dataset.label; }
            return r.name + ': actual ' + fmtP(r.y) + ', expected ' + fmtP(r.x) + ', gap ' + signPts(r.gap) + ' pts';
          } } }
        },
        scales: {
          x: xAxis(p, { min: lo, max: hi, title: { display: true, text: 'Expected protection rate from origin mix (leave-one-out)', color: p.muted },
                        ticks: { color: p.muted, callback: function (v) { return fmtP(v, 0); } } }),
          y: yAxis(p, { min: lo, max: hi, title: { display: true, text: 'Actual protection rate', color: p.muted },
                        ticks: { color: p.muted, callback: function (v) { return fmtP(v, 0); } } })
        }
      }
    });
    document.getElementById('sc-note').textContent = 'Leave-one-out correlation between actual and expected: ' +
      fmtF(S.loo_corr, 2) + ' (' + S.loo_n + ' asylum countries with at least 100,000 substantive decisions). Each expected rate uses origin protection rates computed without that country.';
    var rows = sc.slice().sort(function (a, b) { return b.gap - a.gap; });
    document.getElementById('gap-table').innerHTML =
      '<thead><tr><th>Asylum country</th><th class="n">Substantive decisions</th><th class="n">Actual</th><th class="n">Expected</th><th class="n">Gap (pts)</th></tr></thead><tbody>' +
      rows.map(function (s) {
        return '<tr><td>' + esc(s.name) + '</td><td class="n">' + fmtN(s.sub) + '</td><td class="n">' + fmtP(s.actual) +
               '</td><td class="n">' + fmtP(s.expected) + '</td><td class="n">' + signPts(s.gap) + '</td></tr>';
      }).join('') + '</tbody>';
  }

  // ---------- 4. forecast
  function renderForecast() {
    var p = pal(), f = DATA.forecast;
    var metric = document.querySelector('input[name="fc-metric"]:checked').value;
    var isR2 = metric === 'r2';
    setChart('fc', 'fc-chart', {
      type: 'bar',
      data: {
        labels: f.map(function (m) { return m.model; }),
        datasets: [{
          label: isR2 ? 'Out-of-time R² (log scale)' : 'MAE, persons',
          data: f.map(function (m) { return isR2 ? m.r2 : m.mae; }),
          backgroundColor: f.map(function (m) { return /not a forecast/.test(m.model) ? p.grey : p.accent; })
        }]
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false, animation: false,
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: function (c) {
            return isR2 ? 'R² ' + fmtF(c.parsed.x, 3) : 'MAE ' + fmtN(c.parsed.x) + ' persons';
          } } }
        },
        scales: {
          x: xAxis(p, isR2 ? { min: 0, max: 1, ticks: { color: p.muted } } : { beginAtZero: true, ticks: { color: p.muted, callback: function (v) { return fmtN(v); } } }),
          y: yAxis(p, { ticks: { color: p.text, autoSkip: false, font: { size: 11 } }, grid: { display: false } })
        }
      }
    });
  }

  // ---------- tabs and wiring
  var RENDER = { overview: renderOverview, origins: renderOrigins, decisions: renderDecisions, forecast: renderForecast };

  function show(name) {
    current = name;
    document.querySelectorAll('nav button').forEach(function (b) {
      b.setAttribute('aria-selected', String(b.getAttribute('data-tab') === name));
    });
    document.querySelectorAll('.panel').forEach(function (s) {
      s.classList.toggle('active', s.id === 'p-' + name);
    });
    if (RENDER[name]) { RENDER[name](); }
  }

  function populate() {
    var sel = document.getElementById('or-select');
    sel.innerHTML = DATA.origins.map(function (o) {
      return '<option value="' + esc(o.iso) + '">' + esc(o.name) + ' (' + fmtN(o.total) + ')</option>';
    }).join('');
    sel.value = DATA.origins.some(function (o) { return o.iso === 'SYR'; }) ? 'SYR' : sel.options[0].value;
  }

  function fillList(id, items) {
    document.getElementById(id).innerHTML = items.map(function (x) { return '<li>' + x + '</li>'; }).join('');
  }

  function init() {
    renderTiles();
    populate();
    fillList('cv-read', DATA.caveats.read);
    fillList('cv-notest', DATA.caveats.notest);
    document.querySelectorAll('nav button').forEach(function (b) {
      b.addEventListener('click', function () { show(b.getAttribute('data-tab')); });
    });
    document.querySelectorAll('input[name="ov-type"], #ov-usa').forEach(function (el) {
      el.addEventListener('change', function () { renderOverview(); });
    });
    document.getElementById('or-select').addEventListener('change', renderOrigins);
    document.querySelectorAll('input[name="fc-metric"]').forEach(function (el) {
      el.addEventListener('change', renderForecast);
    });
    if (window.matchMedia) {
      var mq = window.matchMedia('(prefers-color-scheme: dark)');
      var again = function () { if (RENDER[current]) { RENDER[current](); } };
      if (mq.addEventListener) { mq.addEventListener('change', again); } else if (mq.addListener) { mq.addListener(again); }
    }
    if (typeof Chart === 'undefined') {
      document.querySelectorAll('.card .chart').forEach(function (el) {
        el.insertAdjacentHTML('afterend', '<p class="note warn">Chart.js did not load. The charts need internet access to the cdnjs CDN; the tables and text still work.</p>');
      });
    }
    show('overview');
  }

  init();
})();
</script>
</body>
</html>
"""

os.makedirs(OUT_DIR, exist_ok=True)
page = TEMPLATE.replace("__DATA__", embed(DATA))
with open(OUT_FILE, "w", encoding="utf-8") as fh:
    fh.write(page)

# ---------------------------------------------------------------- key numbers for comparison
print("written:", os.path.relpath(OUT_FILE, REPO), f"({os.path.getsize(OUT_FILE) / 1024:.1f} KB)")
print(f"2023 new applications: {int(new_y[2023]):,}")
print(f"2008 / 2009 new applications: {int(new_y[2008]):,} / {int(new_y[2009]):,}; 2008-09 average: {base:,.0f}")
print(f"growth 2008-09 avg to 2023: {growth:.2f}x (excluding USA: {growth_ex:.2f}x); peak year in 2006-24: {peak_year}")
print(f"LOO correlation actual vs expected (n={len(scatter)}): {loo_corr:.3f}")
print(f"global protection rate 2000-2025: {prot_all:.4f}; closed share: {closed_all:.4f}; recognised share of substantive: {recog_share:.4f}")
print(f"zero-death origin-year share of new applications 2006-24: {zero_share:.4f}")
print(f"2025: {len(missing_2025)} of 2024 countries missing (USA missing: {USA in missing_2025}); both-years ratio 2025/2024: {ratio_2025:.3f}")
print(f"origin totals 2006-24: SYR {int(tot_o.get('SYR', 0)):,}; VEN {int(tot_o.get('VEN', 0)):,}; top-40 cutoff {int(tot_o.iloc[39]):,}")
gaps = {s["iso"]: s["gap"] for s in scatter}
print("gaps (actual - expected) for findings-6 countries:",
      {k: round(gaps[k], 3) for k in ["ZAF", "JPN", "SWE", "RUS", "MEX", "CAN"] if k in gaps})
print("forecast rows:", [(f["model"], f["r2"]) for f in forecast])
print("caveat bullets parsed: read", len(read_bullets), "not established", len(not_est))
