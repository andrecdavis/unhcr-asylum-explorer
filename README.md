# UNHCR Asylum Explorer

An exploration of UNHCR asylum applications, asylum decisions and forced-displacement data, joined to UCDP conflict data. The findings are in [reports/findings.md](reports/findings.md), and [app/index.html](app/index.html) presents them interactively.

## Layout

- `scripts/`: the analysis, numbered in run order.
  - `01`-`04` profile each source: applications, decisions, displacement stocks and demographics, and conflict.
  - `05` is the cross-dataset analysis.
  - `06`-`09` are robustness checks.
  - `10` builds the app.
- `outputs/`: tables written by the scripts, plus each script's printed log (`NN_name.log`).
- `figures/`: charts written by scripts `01`-`04`.
- `reports/findings.md`: the write-up. Each number names the script that produces it.
- `app/index.html`: a single-file interactive app with all data embedded. Charts load Chart.js 4.4.1 from cdnjs.

## Data

The raw CSVs are not in this repository; the UCDP event file alone is 250 MB. Put them in the folder that contains this repository, or point `UNHCR_DATA_DIR` at the folder that holds them:

- UNHCR Refugee Data Finder:
  - `asylum_applications_1951_2025.csv`
  - `asylum_decisions_1951_2025.csv`
  - `forced_displacement_1951_2025_correct.csv`
  - `persons_of_concern_demographics.csv`
  - `persons_of_concern_demographics_origin.csv`
- UCDP:
  - `GEDEvent_v25_1.csv` (Georeferenced Event Dataset v25.1)
  - `UcdpPrioConflict_v25_1.csv` (UCDP/PRIO Armed Conflict Dataset v25.1)
- `gnwo_to_iso_codes.csv`: an ISO-3166 country table.

## Running

Python 3 with pandas, numpy, matplotlib and scikit-learn. Scripts can be run from any directory:

```bash
for s in scripts/[01][0-9]_*.py; do python "$s" > "outputs/$(basename "$s" .py).log"; done
```

`06` must run before `07` and `08`, which read its extended conflict panel.

## Citations

- Davies, S., Pettersson, T., Sollenberg, M., & Öberg, M. (2025). Organized violence 1989–2024, and the challenges of identifying civilian victims. *Journal of Peace Research*, 62(4).
- Sundberg, R., & Melander, E. (2013). Introducing the UCDP Georeferenced Event Dataset. *Journal of Peace Research*, 50(4).
- UNHCR Refugee Data Finder, https://www.unhcr.org/refugee-statistics/
