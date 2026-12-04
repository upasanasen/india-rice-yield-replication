"""SHAP for the Random Forest and the charts used in the README."""
from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GREY, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "axes.axisbelow": True, "figure.dpi": 160, "savefig.bbox": "tight"})
ORDER = ["CatBoost", "Random Forest", "LightGBM", "XGBoost"]


def title(ax, t, sub):
    ax.set_title(t, loc="left", fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=9, color=MUTED)


# 1 replication against the paper
m = pd.read_csv(RES / "metrics_test_2019_2020.csv"); s = pd.read_csv(RES / "sensitivity.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
for ax, exp, lab in zip(axes, ("Experiment 1", "Experiment 2"), ("EO features + Year + District", "EO features only")):
    paper = [m[(m.model == k) & m.experiment.str.startswith(exp)].paper_R2.iloc[0] for k in ORDER]
    main = [m[(m.model == k) & m.experiment.str.startswith(exp)].R2.iloc[0] for k in ORDER]
    bal = [s[(s.model == k) & (s.experiment == exp) & s.variant.str.startswith("A")].R2.iloc[0] for k in ORDER]
    x = np.arange(4); w = 0.26
    for off, vals, col, name in ((-w, paper, GREY, "Paper"), (0, bal, BLUE, "Mine, balanced panel"), (w, main, ORANGE, "Mine, all matched districts")):
        ax.bar(x + off, vals, w - 0.02, color=col, label=name)
        for xi, v in zip(x + off, vals): ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(ORDER); ax.set_ylim(0, 1); ax.set_title(f"{exp}: {lab}", loc="left", fontsize=10)
axes[0].set_ylabel("R² on 2019 and 2020"); axes[0].legend(frameon=False, loc="upper left", fontsize=8, ncol=3, bbox_to_anchor=(0, 1.22))
fig.suptitle("Replication against the published results", x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.08)
fig.savefig(FIG / "01_replication_vs_paper.png"); plt.close(fig)

# 2 benchmark
b = m[m.model == "District-mean benchmark"].iloc[0]
fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(4); w = 0.36
e1 = [m[(m.model == k) & m.experiment.str.startswith("Experiment 1")].RMSE.iloc[0] for k in ORDER]
e2 = [m[(m.model == k) & m.experiment.str.startswith("Experiment 2")].RMSE.iloc[0] for k in ORDER]
ax.bar(x - w / 2, e1, w - 0.03, color=BLUE, label="EO + Year + District"); ax.bar(x + w / 2, e2, w - 0.03, color=ORANGE, label="EO only")
for xi, v in list(zip(x - w / 2, e1)) + list(zip(x + w / 2, e2)): ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
ax.axhline(b.RMSE, color=INK, lw=1.2, ls="--"); ax.text(3.55, b.RMSE + 0.012, f"District mean: {b.RMSE:.2f}", ha="right", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(ORDER); ax.set_ylabel("RMSE, tonnes per hectare (lower is better)"); ax.set_ylim(0, 0.85)
ax.legend(frameon=False, ncol=2, loc="upper left")
title(ax, "Do the models beat a district's own average?", "Test years 2019 and 2020. Dashed line: predict each district from its 2001 to 2018 mean yield.")
fig.savefig(FIG / "02_models_vs_district_mean.png"); plt.close(fig)

# 3 unseen districts
u = pd.read_csv(RES / "metrics_unseen_districts.csv"); u = u[u.features == "EO only"].set_index("model").loc[ORDER]
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(4)
ax.bar(x, u.R2_mean, 0.5, color=AQUA); ax.errorbar(x, u.R2_mean, yerr=[u.R2_mean - u.R2_min, u.R2_max - u.R2_mean], fmt="none", ecolor=INK, lw=1, capsize=4)
for xi, v in zip(x, u.R2_mean): ax.text(xi + 0.3, v, f"{v:.2f}", va="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(ORDER); ax.set_ylim(0, 1); ax.set_ylabel("R², mean of five folds")
title(ax, "Transfer to districts the model has never seen", "EO features only. Five folds grouped by district. Whiskers show the weakest and strongest fold.")
fig.savefig(FIG / "03_unseen_districts.png"); plt.close(fig)

# 4 SHAP for the Random Forest, EO features only
t = pd.read_csv(ROOT / "data" / "processed" / "model_table.csv"); t = t[t.complete & ~t.outlier_3sd]
EO = [c for c in t.columns if c[-3] == "_" and c[-2:].isdigit()]
tr, te = t[t.year <= 2018], t[t.year >= 2019]
rf = RandomForestRegressor(random_state=42, n_jobs=-1).fit(tr[EO], tr.yield_t_ha)
sv = shap.TreeExplainer(rf).shap_values(te[EO].sample(300, random_state=42), check_additivity=False)
imp = pd.Series(np.abs(sv).mean(0), index=EO).sort_values(ascending=False)
imp.rename("mean_abs_shap").rename_axis("feature").to_csv(RES / "shap_random_forest.csv")
byvar = imp.groupby(lambda c: c.rsplit("_", 1)[0]).sum().sort_values(ascending=False)
byvar.rename("sum_mean_abs_shap").rename_axis("variable").to_csv(RES / "shap_by_variable.csv")
top = imp.head(15)[::-1]
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.barh(top.index, top.values, color=BLUE, height=0.65)
ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID); ax.set_xlabel("Mean absolute SHAP value, tonnes per hectare")
title(ax, "What drives the Random Forest", "Top 15 of 49 features. Suffix is the month, for example swvl1_08 is soil water in August.")
fig.savefig(FIG / "04_shap_random_forest.png"); plt.close(fig)
print(imp.head(10).round(4).to_string()); print(byvar.round(3).to_string())
