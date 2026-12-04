"""Aggregate ERA5 and NDVI rasters to GADM districts and build the model table.

ERA5: mean of all 0.25 degree cells that touch the district.
NDVI: mean of the 0.05 degree cells inside the district where CROPGRIDS reports
rice harvested area above zero. Districts with no rice cell get no NDVI and are dropped.
"""
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from rasterio import features
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
MONTHS = [5, 6, 7, 8, 9, 10, 11]
VARS = {"t2m": "t2m", "tp": "tp", "pev": "pev", "lai_lv": "lai", "swvl1": "swvl1", "sp": "sp"}

gdf = gpd.read_file(RAW / "gadm41_IND_2.json")[["GID_2", "NAME_1", "NAME_2", "geometry"]]
gdf = gdf.dissolve(by="GID_2", as_index=False)


def district_cells(transform, shape, all_touched):
    out = {}
    for gid, geom in zip(gdf.GID_2, gdf.geometry):
        m = features.rasterize([(geom, 1)], out_shape=shape, transform=transform, all_touched=all_touched, dtype="uint8")
        out[gid] = np.flatnonzero(m)
    return out


# ---------- ERA5
ds = xr.open_dataset(RAW / "era5_monthly_india_2001_2020.nc")
tname = "valid_time" if "valid_time" in ds.dims else "time"
ds = ds.sortby("latitude", ascending=False)
lat, lon = ds.latitude.values, ds.longitude.values
res = float(abs(lat[1] - lat[0]))
tr = from_origin(lon.min() - res / 2, lat.max() + res / 2, res, res)
cells = district_cells(tr, (lat.size, lon.size), all_touched=True)
times = pd.to_datetime(ds[tname].values)
rows = {}
for v, short in VARS.items():
    a = ds[v].values.reshape(len(times), -1)
    for gid, idx in cells.items():
        vals = np.nanmean(a[:, idx], axis=1) if idx.size else np.full(len(times), np.nan)
        for t, x in zip(times, vals):
            rows.setdefault((gid, t.year), {})[f"{short}_{t.month:02d}"] = x
era = pd.DataFrame.from_dict(rows, orient="index"); era.index.names = ["GID_2", "year"]

# ---------- NDVI, masked by rice area
W, N, RES, NX, NY = 67.0, 38.0, 0.05, 620, 640
tr5 = from_origin(W, N, RES, RES)
cg = xr.open_dataset(RAW / "CROPGRIDSv1.08_rice.nc")["harvarea"].sortby("lat", ascending=False)
cg = cg.sel(lat=slice(N, N - NY * RES), lon=slice(W, W + NX * RES))
assert cg.shape == (NY, NX), cg.shape
rice = (np.nan_to_num(cg.values, nan=0.0) > 0).ravel()
cells5 = district_cells(tr5, (NY, NX), all_touched=False)
nrows, ncell = {}, {}
for y in range(2001, 2021):
    a = np.load(PROC / "ndvi" / f"ndvi_{y}.npy").reshape(len(MONTHS), -1)
    for gid, idx in cells5.items():
        idx = idx[rice[idx]]; ncell[gid] = idx.size
        if idx.size == 0: continue
        with np.errstate(all="ignore"):
            vals = np.nanmean(a[:, idx], axis=1)
        nrows[(gid, y)] = {f"ndvi_{m:02d}": x for m, x in zip(MONTHS, vals)}
ndvi = pd.DataFrame.from_dict(nrows, orient="index"); ndvi.index.names = ["GID_2", "year"]

# ---------- merge with yield
y = pd.read_csv(PROC / "yield_kharif_rice_2001_2020.csv")
t = y.merge(era.reset_index(), on=["GID_2", "year"], how="left").merge(ndvi.reset_index(), on=["GID_2", "year"], how="left")
feat = [c for c in t.columns if c[-3] == "_" and c[-2:].isdigit()]
t["complete"] = t[feat].notna().all(axis=1)
t.to_csv(PROC / "model_table.csv", index=False)
pd.Series(ncell, name="rice_cells").rename_axis("GID_2").to_csv(PROC / "rice_cells_per_district.csv")
s = dict(features=len(feat), rows=len(t), complete=int(t.complete.sum()), outliers=int(t.outlier_3sd.sum()),
         districts=t.GID_2.nunique(), districts_no_rice_cells=int(sum(1 for g in t.GID_2.unique() if ncell.get(g, 0) == 0)))
pd.Series(s).to_csv(ROOT / "results" / "model_table_summary.csv", header=["value"]); print(s)
