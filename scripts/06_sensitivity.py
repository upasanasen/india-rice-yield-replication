"""Two checks on choices the paper leaves open.

A. Balanced panel: keep only districts with a complete record in all 20 years.
   The paper models 247 districts with about 256 rows a year, which suggests a
   near-balanced panel.
B. Year pairing: pair each crop year with the climate of the following calendar
   year instead of the monsoon year. The paper says its yield year is the harvest
   year but does not say which climate year it used.
"""
from pathlib import Path
import warnings
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
t0 = pd.read_csv(ROOT / "data" / "processed" / "model_table.csv")
EO = [c for c in t0.columns if c[-3] == "_" and c[-2:].isdigit()]
MODELS = {"CatBoost": lambda: CatBoostRegressor(random_seed=42, verbose=0),
          "Random Forest": lambda: RandomForestRegressor(random_state=42, n_jobs=-1),
          "LightGBM": lambda: LGBMRegressor(random_state=42, verbose=-1),
          "XGBoost": lambda: XGBRegressor(random_state=42, n_jobs=-1)}


def run(t, label):
    t = t[t.complete & ~t.outlier_3sd].copy()
    tr, te = t[t.year <= 2018].copy(), t[t.year >= 2019].copy()
    dm = tr.groupby("GID_2").yield_t_ha.mean()
    for d in (tr, te): d["district_te"] = d.GID_2.map(dm).fillna(tr.yield_t_ha.mean())
    out = []
    for name, mk in MODELS.items():
        for exp, cols in (("Experiment 1", EO + ["year", "district_te"]), ("Experiment 2", EO)):
            m = mk(); m.fit(tr[cols], tr.yield_t_ha); p = m.predict(te[cols])
            out.append(dict(variant=label, model=name, experiment=exp, R2=r2_score(te.yield_t_ha, p),
                            MAE=mean_absolute_error(te.yield_t_ha, p), RMSE=mean_squared_error(te.yield_t_ha, p) ** 0.5,
                            train_rows=len(tr), test_rows=len(te), districts=t.GID_2.nunique()))
    return out


rows = run(t0, "Main: all matched districts, monsoon-year pairing")
ok = t0[t0.complete & ~t0.outlier_3sd].groupby("GID_2").year.nunique()
rows += run(t0[t0.GID_2.isin(ok[ok == 20].index)], "A: balanced panel, districts with all 20 years")
# B: shift features one year forward. Crop year y gets the climate and NDVI of year y + 1.
f = t0[["GID_2", "year"] + EO].copy(); f["year"] -= 1
shift = t0.drop(columns=EO + ["complete"]).merge(f, on=["GID_2", "year"], how="left")
shift["complete"] = shift[EO].notna().all(axis=1)
rows += run(shift, "B: climate of the following calendar year")
r = pd.DataFrame(rows); r.to_csv(ROOT / "results" / "sensitivity.csv", index=False)
pd.set_option("display.width", 200)
print(r.pivot_table(index=["variant", "experiment"], columns="model", values="R2").round(3).to_string())
print(r.groupby("variant")[["train_rows", "test_rows", "districts"]].first().to_string())
