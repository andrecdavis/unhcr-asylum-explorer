# UNHCR Asylum Explorer: Does Conflict Explain Who Seeks Asylum?

<p align="center">
  <a href="https://andrecdavis.github.io/unhcr-asylum-explorer/"><img src="images/app_overview.png" width="760" alt="UNHCR Asylum Explorer: overview tab of the interactive app"></a>
</p>

<p align="center"><b><a href="https://andrecdavis.github.io/unhcr-asylum-explorer/">Interactive app</a></b> · <a href="reports/findings.md">Full findings</a></p>

**▶ Interactive version: [andrecdavis.github.io/unhcr-asylum-explorer](https://andrecdavis.github.io/unhcr-asylum-explorer/)**. It has an application trend with and without the USA, an origin explorer that sets each country's applications against its conflict deaths, decision rates over time, an expected-vs-actual grant-rate scatter and the forecast comparison.

## Introduction and question

We combine UNHCR's asylum **applications**, asylum **decisions** and **forced-displacement** statistics with UCDP data on **conflict deaths** to answer one question: *how much does armed conflict explain who applies for asylum, where, and who is granted protection?*

The data needs care before any of it can be summed. Rows overlap across application types and decision levels, a valid code is read as missing by default, and the latest year is incomplete. Every number below comes from a script in `scripts/`, which [reports/findings.md](reports/findings.md) cites line by line.

> **The largest caveat:** asylum applications are not displacement. Most people fleeing war never file an asylum claim; they are recognized as a group, receive temporary protection, or stay inside their own country. This study is about **asylum claims**, not about everyone forced from home.

## Contents
1. [Data at a glance](#data-at-a-glance)
2. [More claims, and not only from war zones](#more-claims-and-not-only-from-war-zones)
3. [Does conflict predict applications?](#does-conflict-predict-applications)
4. [Who gets protection](#who-gets-protection)
5. [Key findings](#key-findings)
6. [Limitations](#limitations)
7. [Future work](#future-work)
8. [Project structure and reproduction](#project-structure-and-reproduction)

## Data at a glance

| New asylum applications, 2006-24 | Asylum decisions, 2000-25 | Countries of asylum | Conflict deaths recorded, 1989-2024 |
|:-:|:-:|:-:|:-:|
| **27.7M** | **33.7M** | **186** | **3.96M** |

Sources:
- **UNHCR Refugee Data Finder:** applications and decisions by year, country of asylum and country of origin (2000-2025), and displacement stocks (1951-2025).
- **UCDP:** 385,918 georeferenced events of organized violence (GED v25.1) and the UCDP/PRIO conflict-year list.

UCDP records conflicts by Gleditsch-Ward number and country name; UNHCR uses ISO3 codes. We join them by ISO3, with a manual name map for the 24 GED country names that differ from the ISO list.

**Three things to fix before counting.**
- **"NA" is a code, not a gap.** Default pandas parsing turns it into missing values and silently drops 2.6-2.7M applications and decisions. Every file is read with `keep_default_na=False`.
- **Rows overlap.** One origin-destination-year can appear as new, repeat and appeal applications, at several decision levels, in persons and in cases. Summing all rows gives 38.5M applications; only 29.1M are new (type N). Before 2006 almost everything is coded "V", so the new-applications series starts in 2006.
- **2025 is partial.** 29 of 2024's reporting countries, including the USA, have no 2025 rows yet, and the rest sit at 0.42 of their 2024 volume.

## More claims, and not only from war zones

New applications rose **4.7x from the 2008-09 trough to the 2023 peak** (0.76M to 3.54M). The United States supplied 41% of that increase, and the rest of the world grew 3.3x. The rise is not an artifact of more countries reporting: a fixed panel of 75 countries that reported every year grew 6.2x.

<p align="center"><img src="images/01_new_applications_by_year.png" width="800"></p>

**Venezuela ties Syria as the largest origin** (about 2.03M new applications each, 2006-24), even though UCDP records fewer than 1,000 conflict deaths in Venezuela over that period. Eritrea, Nicaragua, Cuba, Honduras, Zimbabwe and China are all top-40 origins with little or no recorded armed conflict.

<p align="center"><img src="images/02_origins_apps_vs_deaths.png" width="800"></p>
<p align="center"><em>Each dot is one of the 40 largest origins. Orange: 1,000+ UCDP conflict deaths in 2006-24.</em></p>

**A third to a half of new claims come from origins without active war**, and that share has not risen. It was 35% in 2006-10 and 35% again in 2022-24, with a dip during the Syrian peak of 2011-15. 23.5% of new applications come from origin-years with zero recorded conflict deaths. The share depends on the cutoff and window (15% to 39%) and is concentrated in the USA: 61% of US claims come from low-conflict origins, against 27% elsewhere.

## Does conflict predict applications?

Conflict and applications are related: an origin's applications rise about 0.06% for every 1% rise in last year's conflict deaths, after controlling for its own recent applications (p = 0.015). But **conflict adds nothing to a forecast.**

We trained on 2008-2019 and tested on 2020-2024, predicting each origin's (log) new applications:

<p align="center"><img src="images/03_forecast_comparison.png" width="800"></p>

| Model | Out-of-sample R² | Mean abs. error (persons) |
|---|:-:|:-:|
| Last year's count (random walk) | 0.904 | 5,374 |
| Two lags of applications (AR 2) | 0.910 | 5,320 |
| AR 2 + lagged conflict deaths | **0.911** | **5,293** |
| Conflict deaths only | 0.301 | 11,873 |

The result held under every alternative we tried:
- other conflict measures: civilian deaths, event counts, violence type, UCDP/PRIO intensity, conflict-onset flags
- a gradient-boosted tree model
- errors weighted by applicant volume, and the top 30 origins only
- other train/test splits and 2-3 year horizons
- excluding Ukraine and the COVID years

Last year's count is still a weak forecast in absolute terms: it misses by 45% when errors are weighted by applicants.

**Why so little?** War displacement mostly bypasses the asylum system. In 2022 the number of Ukrainians abroad rose by 5.66M, but Ukrainians filed only 150,695 new asylum applications; most were given temporary protection outside the asylum procedure. The pattern reverses for some non-war origins: Nicaraguans filed 21 times more applications than their refugee population abroad grew.

<p align="center"><img src="images/04_stock_vs_applications.png" width="800"></p>

## Who gets protection

Of 33.7M decisions in 2000-2025, **31% closed a case without a ruling** (withdrawn, abandoned or transferred). Of the rest, **32.9% granted refugee status and 46.5% granted some form of protection.** The protection rate has risen, from about 36% in the 2000s to 53% in 2020-24. Procedures run by UNHCR grant 76%, against 44% for national procedures.

<p align="center"><img src="images/05_decision_rates_by_year.png" width="800"></p>

Dividing recognitions by *all* decisions, closures included, gives 22.7% and makes asylum systems look harsher than they are.

**Destinations differ, and only partly because of who applies.** For each country of asylum we computed the protection rate it would have if each nationality fared as it does in *other* countries, weighted by that country's own mix of applicants (2015-2025, 23 countries with 100,000+ substantive decisions). Actual and expected rates correlate at **0.59**, so the origin mix explains about a third of the variation.

<p align="center"><img src="images/06_actual_vs_expected_protection.png" width="640"></p>
<p align="center"><em>Dot size scales with decisions. Above the line: more generous than the origin mix predicts.</em></p>

| Below expectation | Gap | Above expectation | Gap |
|---|:-:|---|:-:|
| South Africa | −33 pts | Russia (mostly Ukrainians) | +51 pts |
| Japan | −32 pts | Mexico | +39 pts |
| Sweden | −21 pts | Canada | +30 pts |

**Single-nationality comparisons mislead easily.** Afghans received protection in 98.8% of US decisions but 28.6% of Swedish ones (2015+). However, 45,091 of the 46,155 US decisions concern the 2022-24 post-evacuation cohort, while Sweden's are mostly 2015-era arrivals pooled across appeals. Sweden's first-instance rate alone is 40.1%. Countries also record decision levels differently: Germany reports mostly "NA" and judicial-review levels, and the USA has no first-instance rows.

## Key findings

1. **Applications grew 4.7x from 2008-09 to 2023**, 3.3x outside the USA, and the growth is real rather than a reporting artifact.
2. **A third to a half of new claims come from origins without active war**, a share that has not risen and is concentrated in the USA. Venezuela ties Syria as the largest origin.
3. **Conflict is related to applications but does not improve a forecast.** Last year's count does as well as any model with conflict in it, across every measure, model and split tested.
4. **Asylum applications under-count war displacement.** In 2022, Ukraine's refugee population abroad grew by 5.66M, about 38 times its 150,695 asylum claims.
5. **About half of substantive decisions grant protection, and the rate has risen** from ~36% in the 2000s to ~53% in 2020-24.
6. **Who applies explains about a third of the gap between destinations.** South Africa, Japan and Sweden grant far less than their origin mix predicts; Russia, Mexico and Canada far more.

## Limitations

1. **Applications are not people.** Rows overlap across application types and decision levels, and about 20% of new-application volume (mostly the USA) is reported at more than one level. Whether those overlaps are the same people cannot be determined from the data.
2. **UCDP counts organized violence only.** Gang violence, repression and economic collapse are not in it, so "low-conflict" origins such as Venezuela, Eritrea or Honduras are not necessarily safe. Deaths are recorded where fighting happens, not by the victims' nationality: Gaza deaths fall under Israel, and Kosovo under Serbia.
3. **Coverage changes over time.** 2025 is partial, the new-application code only exists from 2006, and the age and sex breakdown covers only about 57% of the 2024 displaced population, so no demographic finding is reported.
4. **Decisions do not follow application cohorts.** A year's decisions mix claims filed in different years, so grant rates cannot be read as the fate of that year's applicants.

## Future work

- Add non-UCDP measures of danger (homicide rates, political-terror scales, economic collapse) to test whether they explain the "low-conflict" origins.
- Model destination choice: why claims from the same origin go to the USA, Germany or a neighboring country.
- Re-run the analysis once UNHCR publishes full-year 2025 data.

## Project structure and reproduction

The raw CSVs are not in the repository; the UCDP event file alone is 250 MB. Download them, then put them in the folder that contains this repository or point `UNHCR_DATA_DIR` at them:

- **UNHCR [Refugee Data Finder](https://www.unhcr.org/refugee-statistics/):**
  - `asylum_applications_1951_2025.csv`
  - `asylum_decisions_1951_2025.csv`
  - `forced_displacement_1951_2025_correct.csv`
  - `persons_of_concern_demographics.csv`
  - `persons_of_concern_demographics_origin.csv`
- **[UCDP](https://ucdp.uu.se/downloads/):**
  - `GEDEvent_v25_1.csv`
  - `UcdpPrioConflict_v25_1.csv`
- `gnwo_to_iso_codes.csv`, an ISO-3166 country table.

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy matplotlib scikit-learn
for s in scripts/[01][0-9]_*.py; do python "$s" > "outputs/$(basename "$s" .py).log"; done
python -m http.server 8000 --directory app      # http://localhost:8000
```

```
├── scripts/    01-04 profile each source, 05 cross-dataset analysis, 06-09 robustness checks,
│               10 builds the app, 11 makes the README figures (run in order)
├── outputs/    tables written by the scripts, plus each script's printed log (NN_name.log)
├── figures/    profiling charts from scripts 01-04
├── images/     README figures from scripts/11_readme_figures.py, and the app screenshot
├── reports/    findings.md: every result with the script that produces it
└── app/        single-file interactive app (published by GitHub Pages); data embedded, charts via Chart.js
```

### Citations

- Davies, S., Pettersson, T., Sollenberg, M., & Öberg, M. (2025). Organized violence 1989–2024, and the challenges of identifying civilian victims. *Journal of Peace Research*, 62(4).
- Sundberg, R., & Melander, E. (2013). Introducing the UCDP Georeferenced Event Dataset. *Journal of Peace Research*, 50(4).
- UNHCR Refugee Data Finder, https://www.unhcr.org/refugee-statistics/
