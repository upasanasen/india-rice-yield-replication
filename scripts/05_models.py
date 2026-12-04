"""Train and test the four tree models in the paper's two experiments, then my two additions.

Experiment 1: 49 earth observation features plus Year and District.
Experiment 2: the 49 earth observation features only.
Train 2001 to 2018, test 2019 and 2020, as in the paper.

Addition 1: district-mean benchmark. Predict each test yield from the same
district's mean yield in the training years.
Addition 2: unseen-district test. Five-fold cross-validation grouped by district,
so no district is in both training and test.

The paper reports no hyperparameters or seeds. I use each library's defaults
with random_state 42. District enters as the training-period mean yield of the
district (target encoding) for Random Forest, LightGBM and XGBoost, and as a
native categorical feature for CatBoost.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 42
t = pd.read_csv(ROOT / "data" / "processed" / "model_table.csv")
t = t[t.complete & ~t.outlier_3sd].reset_index(drop=True)
EO = [c for c in t.columns if c[-3] == "_" and c[-2:].isdigit()]
train, test = t[t.year <= 2018].copy(), t[t.year >= 2019].copy()
dmean = train.groupby("GID_2").yield_t_ha.mean()
for d in (train, test, t):
    d["district_te"] = d.GID_2.map(dmean).fillna(train.yield_t_ha.mean())

MODELS = {
    "CatBoost": lambda: CatBoostRegressor(random_seed=SEED, verbose=0),
    "Random Forest": lambda: RandomForestRegressor(random_state=SEED, n_jobs=-1),
    "LightGBM": lambda: LGBMRegressor(random_state=SEED, verbose=-1),
    "XGBoost": lambda: XGBRegressor(random_state=SEED, n_jobs=-1),
}
PAPER = {"CatBoost": (0.82, 0.67), "Random Forest": (0.80, 0.63), "LightGBM": (0.80, 0.64), "XGBoost": (0.78, 0.61)}


def metrics(y, p):
    return dict(R2=r2_score(y, p), MAE=mean_absolute_error(y, p), RMSE=mean_squared_error(y, p) ** 0.5,
                MAPE=mean_absolute_percentage_error(y, p))


def fit_predict(name, Xtr, ytr, Xte, cat=None):
    m = MODELS[name]()
    if name == "CatBoost" and cat:
        m.fit(Xtr, ytr, cat_features=cat)
    else:
        m.fit(Xtr.drop(columns=cat or []), ytr); Xte = Xte.drop(columns=cat or [])
    return m, m.predict(Xte)


rows, preds = [], test[["GID_2", "NAME_1", "NAME_2", "year", "yield_t_ha"]].copy()
for name in MODELS:
    if name == "CatBoost":
        cols, cat = EO + ["year", "GID_2"], ["GID_2"]
    else:
        cols, cat = EO + ["year", "district_te"], None
    _, p1 = fit_predict(name, train[cols], train.yield_t_ha, test[cols], cat)
    _, p2 = fit_predict(name, train[EO], train.yield_t_ha, test[EO])
    preds[f"{name}_exp1"], preds[f"{name}_exp2"] = p1, p2
    for exp, p, ref in (("Experiment 1: EO + Year + District", p1, PAPER[name][0]), ("Experiment 2: EO only", p2, PAPER[name][1])):
        rows.append(dict(model=name, experiment=exp, **metrics(test.yield_t_ha, p), paper_R2=ref))
res = pd.DataFrame(rows); res["R2_minus_paper"] = res.R2 - res.paper_R2

# Addition 1: district-mean benchmark (only districts seen in training have a mean)
seen = test.GID_2.isin(dmean.index)
bench = metrics(test.yield_t_ha[seen], test.GID_2[seen].map(dmean))
preds["district_mean_benchmark"] = test.GID_2.map(dmean)
b = pd.DataFrame([dict(model="District-mean benchmark", experiment="No model: training-period mean of the district", **bench)])
res["RMSE_gain_vs_benchmark_pct"] = (1 - res.RMSE / bench["RMSE"]) * 100
res = pd.concat([res, b], ignore_index=True)
res.to_csv(RES / "metrics_test_2019_2020.csv", index=False)
preds.to_csv(RES / "predictions_test_2019_2020.csv", index=False)

# Addition 2: unseen districts, grouped 5-fold over all years
rows = []
gkf = GroupKFold(n_splits=5)
for name in MODELS:
    for label, cols in (("EO only", EO), ("EO + Year", EO + ["year"])):
        fold = []
        for tr, te in gkf.split(t, groups=t.GID_2):
            m = MODELS[name](); m.fit(t.iloc[tr][cols], t.iloc[tr].yield_t_ha)
            fold.append(metrics(t.iloc[te].yield_t_ha, m.predict(t.iloc[te][cols])))
        f = pd.DataFrame(fold)
        rows.append(dict(model=name, features=label, R2_mean=f.R2.mean(), R2_sd=f.R2.std(), MAE_mean=f.MAE.mean(),
                         RMSE_mean=f.RMSE.mean(), MAPE_mean=f.MAPE.mean(), R2_min=f.R2.min(), R2_max=f.R2.max()))
un = pd.DataFrame(rows); un.to_csv(RES / "metrics_unseen_districts.csv", index=False)

info = dict(train_rows=len(train), test_rows=len(test), train_districts=train.GID_2.nunique(), test_districts=test.GID_2.nunique(),
            test_districts_not_in_training=int((~seen).sum()), eo_features=len(EO), paper_train_rows=4606, paper_test_rows=502)
pd.Series(info).to_csv(RES / "sample_sizes.csv", header=["value"])
pd.set_option("display.width", 220); print(info); print(res.round(3).to_string(index=False)); print(un.round(3).to_string(index=False))
