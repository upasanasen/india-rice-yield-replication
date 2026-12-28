# BORLAUG — Benchmark Outcomes, Rice Land, Agroclimate & Unseen-district Generalisation

## Question

How much of district-level rice yield prediction in India is climate signal? Does the model transfer to districts it has never seen?

I replicate De Clercq and Mahdi (2024), "Feasibility of machine learning-based rice yield prediction in India at the district level using climate reanalysis and remote sensing data", Agricultural Systems 220, 104099. The paper says its code is on GitHub but gives no link, and I could not find it. So I wrote every script from the paper's written method. Then I added two tests of my own.

## Short answer

1. **I do not reproduce the published accuracy.** With Year and District as features, the paper reports R² of 0.78 to 0.82. I get 0.64 to 0.65 on all districts I could match, and 0.69 to 0.74 on a balanced panel that is close to the paper's sample size.
2. **Most of the skill is not climate.** A benchmark with no model, the district's own 2001 to 2018 mean yield, has an RMSE of 0.69 t/ha. Models that see only climate and vegetation data score 0.64 to 0.71. Two of the four are no better than the benchmark.
3. **Transfer to unseen districts is moderate.** With whole districts held out, R² is 0.53 to 0.58.

![Replication against the paper](results/figures/01_replication_vs_paper.png)

## Data

| Input | Paper's source | What I used | Same as paper? |
|---|---|---|---|
| Kharif rice yield by district | APY statistics, Directorate of Economics and Statistics | The same series, from the India Data Portal copy | Same source, different extract |
| Climate | ERA5 through the CDS API | ERA5 monthly averaged data on single levels, from the Copernicus Climate Data Store | Yes |
| Vegetation | MODIS NDVI through AppEEARS, product not named | MOD13A1 v6.1 (Terra, 500 m, 16-day), from Microsoft Planetary Computer | Different route, product assumed |
| Rice mask | CROPGRIDS | CROPGRIDS v1.08 rice harvested area | Yes |
| District boundaries | GADM "version 2.0" | GADM 4.1, level 2 | Newer version |

Links, licences and access dates are in `data/SOURCES.md`. Raw files are not in this repository because of their size. The processed tables are.

## Method

1. **Yield table.** Rice, season label "Kharif", 2001 to 2020. I recompute yield as production divided by area. Result: 602 source districts.
2. **District matching.** I match names to GADM within each state: 487 exact, 31 by fuzzy matching at a score of 85 or more, 47 by a hand-checked list of renamed districts. 37 stay unmatched, 23 of them in Telangana. The full table is `data/processed/district_match_table.csv`.
3. **Climate.** Six ERA5 variables, monthly means for May to November: 2 m temperature, total precipitation, potential evaporation, leaf area index of low vegetation, soil water layer 1, surface pressure. District value = mean of all 0.25° cells that touch the district.
4. **Vegetation.** Each 16-day NDVI composite goes to the month of its start date. I average tiles onto the 0.05° grid of the rice mask. District value = mean of cells where CROPGRIDS shows rice. Nine districts have no rice cell and drop out.
5. **Outliers.** I remove district-years more than three standard deviations from the mean of all yields: 27 rows.
6. **Models.** CatBoost, Random Forest, LightGBM and XGBoost. Train on 2001 to 2018, test on 2019 and 2020.
7. **Two experiments, as in the paper.** Experiment 1: 49 earth observation (EO) features plus Year and District. Experiment 2: the 49 EO features only.
8. **SHAP** on the Random Forest.

My sample is 7,513 training rows and 871 test rows across 556 districts. The paper has 4,606 and 502 across 247.

## Results

### Replication, test years 2019 and 2020

| Model | Exp. 1 R², paper | Exp. 1 R², mine | Exp. 2 R², paper | Exp. 2 R², mine |
|---|---|---|---|---|
| CatBoost | 0.82 | 0.64 | 0.67 | 0.51 |
| Random Forest | 0.80 | 0.65 | 0.63 | 0.40 |
| LightGBM | 0.80 | 0.65 | 0.64 | 0.44 |
| XGBoost | 0.78 | 0.64 | 0.61 | 0.49 |

Full metrics (MAE, RMSE, MAPE) are in `results/metrics_test_2019_2020.csv`.

### Sensitivity: a balanced panel

The paper's row counts imply about 256 districts a year, almost the same districts every year. When I keep only districts with a complete 20-year record, I get 266 districts, 4,788 training rows and 532 test rows. That is close to the paper's sample.

| Model | Exp. 1 R² | Exp. 2 R² |
|---|---|---|
| CatBoost | 0.74 | 0.62 |
| Random Forest | 0.73 | 0.49 |
| LightGBM | 0.72 | 0.58 |
| XGBoost | 0.69 | 0.56 |

This closes about half of the gap. The rest I cannot explain from the paper.

### Addition 1: the district-mean benchmark

The paper's only baseline is a Dummy Regressor with R² of -0.13. A fairer test is each district's own history.

| Predictor | RMSE (t/ha) | R² |
|---|---|---|
| District mean, 2001 to 2018, no model | 0.69 | 0.44 |
| Models with EO + Year + District | 0.54 to 0.55 | 0.64 to 0.65 |
| Models with EO only | 0.64 to 0.71 | 0.40 to 0.51 |

Knowing which district it is, and nothing else, gives an R² of 0.44. Adding climate and vegetation data on top lowers RMSE by about 20%. Climate and vegetation data alone do not reliably beat the district mean.

![Benchmark](results/figures/02_models_vs_district_mean.png)

### Addition 2: unseen districts

Five folds grouped by district, EO features only, all years.

| Model | Mean R² | Weakest fold | Strongest fold |
|---|---|---|---|
| Random Forest | 0.58 | 0.47 | 0.67 |
| CatBoost | 0.57 | 0.44 | 0.66 |
| LightGBM | 0.55 | 0.46 | 0.62 |
| XGBoost | 0.53 | 0.42 | 0.60 |

Read this with care. The folds hold out districts, not years. The model still sees other districts in the same year, so this is an easier test than the 2019 and 2020 holdout.

![Unseen districts](results/figures/03_unseen_districts.png)

### What drives the model

Temperature and soil water carry most of the Random Forest's signal, with August the most important month. This agrees with the paper, which names temperature, soil water and leaf area index.

![SHAP](results/figures/04_shap_random_forest.png)

## Assumptions

| Assumption | Reason |
|---|---|
| Crop year 2019-20 is paired with May to November 2019 | Kharif rice grows in that monsoon. The paper says its yield year is the harvest year but not which climate year it used. Pairing with the following calendar year is tested in `results/sensitivity.csv`, but that test loses 2020 and is not comparable. |
| Terra, not Aqua | The paper says "Terra and Aqua" once and "AQUA" once. Aqua data starts in mid-2002 and cannot cover 2001. |
| Library default settings, seed 42 | The paper used PyCaret and reports no hyperparameters, tuning or seeds. |
| District as the training-period mean yield for three models, native category for CatBoost | The paper does not say how District was encoded. The balanced-panel run uses the mean-yield encoding for all four models. |
| Monthly mean of daily precipitation | The paper does not say whether rainfall was summed or averaged. |
| No NDVI quality filtering | The paper describes none. |

## Gaps in the paper that affect replication

- No code link, no hyperparameters, no seeds.
- 52 features are claimed. Seven variables over seven months give 49, or 51 with Year and District.
- Table 1 lists total precipitation twice and leaves out surface pressure, which the text names.
- The source has 367 districts and the model uses 247, with no explanation.
- The MODIS product and the GADM version actually used are unclear.

One thing I found in the yield data: the "Kharif" label has no rice rows for West Bengal, Assam or Kerala. These states report rice under Autumn, Winter and Summer. A filter on "Kharif" therefore leaves out some of India's largest rice states. I cannot confirm that the authors filtered this way.

## Limits

- This is a replication from a written method, not from code. Differences in the district set, the MODIS product and model settings are all possible causes of the gap, and I cannot separate them.
- 37 source districts are unmatched, mostly new districts carved out after the boundary file was drawn. Telangana is under-represented from 2016.
- Two test years is a small test. One unusual monsoon would move every number here.
- Projection to 2050 is out of scope. Satellite vegetation inputs do not exist for future years.

## How to reproduce

```
pip install -r requirements.txt
python scripts/01_yield.py          # needs the APY file and GADM file in data/raw
python scripts/03_ndvi.py           # reads MODIS from Planetary Computer, no account needed
python scripts/04_zonal.py          # needs the ERA5 and CROPGRIDS files in data/raw
python scripts/05_models.py
python scripts/06_sensitivity.py
python scripts/07_shap_charts.py
```

`scripts/02_era5_request.md` gives the exact ERA5 request. A free Copernicus Climate Data Store account is needed for that one download. To skip the downloads, start at `05_models.py`: the model table is in `data/processed/`.

## References

- De Clercq, D. and Mahdi, A. (2024). Feasibility of machine learning-based rice yield prediction in India at the district level using climate reanalysis and remote sensing data. Agricultural Systems, 220, 104099. https://doi.org/10.1016/j.agsy.2024.104099. Open version: https://arxiv.org/abs/2403.07967
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146, 1999-2049.
- Didan, K. (2021). MODIS/Terra Vegetation Indices 16-Day L3 Global 500m SIN Grid V061. NASA LP DAAC.
- Tang, F.H.M. et al. (2024). CROPGRIDS: a global geo-referenced dataset of 173 crops. Scientific Data, 11, 413.
- GADM, Database of Global Administrative Areas, version 4.1. https://gadm.org
- Directorate of Economics and Statistics, Ministry of Agriculture and Farmers Welfare, Government of India. Area, Production and Yield statistics.
- Lundberg, S. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.

## Author

Upasana Sen. Code under the MIT licence. Data belongs to the providers named above.
