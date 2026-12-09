# UNHCR asylum data: findings

Data: UNHCR asylum applications, asylum decisions and forced-displacement stocks (Refugee Data Finder), and UCDP conflict data (GED v25.1 events, UCDP/PRIO conflict-years). Every number below comes from the scripts in `scripts/`; the source script is given in brackets, and the printed logs are in `outputs/*.log`.

## How to read the files (do this before anything else)

- Read every CSV with `keep_default_na=False`. "NA" is a valid application-type and decision-level code; default pandas turns 2.6-2.7M applications/decisions into missing values. [01, 02, 05]
- Applications and decisions cover 2000-2025, not 1951-2025. Only the displacement-stock file goes back to 1951. [01, 02, 03]
- Rows are not unique per year / asylum country / origin. They split by application type, decision level and persons vs cases. Summing all rows gives 38.5M applications; only 29.1M are coded new (type N). [01, 05]
- Before 2006 almost every row is coded "V", so a consistent new-applications series starts in 2006. [05, 08]
- 2025 is incomplete: 29 of 2024's reporting countries are missing, including the USA; the countries present in both years sit at 0.42 of 2024. There is no month field, so nothing can be said about whether applications really fell. Exclude 2025 from trends. [08]
- `gnwo_to_iso_codes.csv` is a plain ISO-3166 table with no Gleditsch-Ward codes. Use `outputs/conflict_country_year.csv` (GED aggregated by country-year, matched to ISO3 by country name; totals match the raw events file). Known flaws: Gaza deaths sit under ISR, Kosovo under SRB. [04, 06]

## Findings

1. **New applications rose about 4.7x from 2008-09 to the 2023 peak** (0.76M to 3.54M), 3.3x excluding the USA, which supplied 41% of the increase. It is not a reporting artefact: a fixed panel of 75 countries that reported every year grows 6.2x. [05, 08, 09]

2. **A third to a half of new claims come from origins without active war, and that share has not risen.** Venezuela ties Syria as the largest origin (about 2.03M each, 2006-24). 23.5% of new applications come from origin-years with zero recorded conflict deaths. The share from low-conflict origins was 35% in 2006-10 and 35% in 2022-24. It is concentrated in the USA (61% of US claims vs 27% elsewhere). The exact share depends heavily on threshold and window (15% to 39%). [05, 08]

3. **Conflict is related to applications but does not improve a forecast.** In-sample elasticity of applications to lagged conflict deaths is about 0.06. Out of sample (train 2008-19, test 2020-24), a random walk scores R² 0.904 and adding conflict gives 0.911; conflict alone gives 0.301. The result holds with other conflict measures (civilian deaths, events, violence type, UCDP/PRIO intensity, onset dummies), a gradient-boosted tree model, volume weighting, the top 30 origins only, other train/test splits, longer horizons, and excluding Ukraine and the COVID years. Two limits: the random walk itself is poor (45% persons-weighted error), and violence outside UCDP's definition (homicide, repression) was not tested. [05, 07]

4. **Asylum applications under-count war displacement.** In 2022 the Ukrainian refugee stock rose by 5.66M against 150,695 new asylum applications. The reverse holds for non-war origins: Nicaragua has 21x more applications than stock growth. Finding 3 is therefore about asylum claims, not displacement, although conflict deaths did not improve one-year stock forecasts either. [05, 08]

5. **About half of substantive decisions grant protection, and the rate has risen.** 2000-2025: 33.7M decisions, 31% closed without a ruling; of the rest, 32.9% refugee status and 46.5% any protection. The rate was about 36% in the 2000s and 53% in 2020-24; government procedures grant 44%, UNHCR-run procedures 76%. Dividing recognitions by all decisions, closures included, gives 22.7% and understates grant rates. [02, 05, 09]

6. **Who applies explains about a third of the destination differences in grant rates.** For each destination, the expected rate weights each origin's protection rate in all other destinations by the destination's own origin mix (2015+, 23 countries with at least 100,000 substantive decisions). Actual and expected rates correlate at 0.59. Relative to their origin mix, South Africa (-0.33), Japan (-0.32) and Sweden (-0.21) grant far less; Russia (+0.51, almost all Ukrainians), Mexico (+0.39) and Canada (+0.30) far more. [05, 09]

7. **Single-nationality comparisons across countries are fragile.** Afghans received protection in 98.8% of US decisions and 28.6% of Swedish ones (2015+), but that compares a 2022-24 post-evacuation cohort (45,091 of 46,155 US decisions) with 2015-era arrivals pooled across appeals; Sweden's first-instance rate is 40.1%. Countries also code decision levels differently (Germany mostly NA/JR, the USA has no first-instance rows), and decisions do not track application cohorts. [05, 09]

## Not established

- Age/sex shares: the breakdown covers only about 57% of the 2024 population, so no demographic finding is reported. [03]
- Whether violence not captured by UCDP explains the non-war origins.
- Whether overlapping rows at several decision levels represent the same people (20% of new-application volume, mostly the USA). [08]
