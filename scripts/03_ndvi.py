"""Monthly MODIS NDVI for India on a 0.05 degree grid, May to November, 2001 to 2020.

Source: MOD13A1 version 6.1 (Terra, 500 m, 16-day composites), read from the
Microsoft Planetary Computer STAC catalogue. Each composite is assigned to the
month of its start date. Tiles are averaged onto a 0.05 degree grid, which is the
grid of the CROPGRIDS rice mask.
"""
import sys, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
import pystac_client, planetary_computer as pc

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "ndvi"; OUT.mkdir(parents=True, exist_ok=True)
W, N, RES, NX, NY = 67.0, 38.0, 0.05, 620, 640
TRANSFORM = from_origin(W, N, RES, RES)
MONTHS = [5, 6, 7, 8, 9, 10, 11]


def read(href):
    for attempt in range(4):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3"):
                with rasterio.open(href) as src, WarpedVRT(src, crs="EPSG:4326", transform=TRANSFORM, width=NX,
                                                         height=NY, resampling=Resampling.average,
                                                         src_nodata=-3000, nodata=-3000) as vrt:
                    a = vrt.read(1).astype("float32")
            a[a == -3000] = np.nan
            return a / 10000.0
        except Exception as e:  # network hiccup: retry
            err = e
    print("FAILED", href[:90], err, flush=True)
    return None


def year(y):
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    items = [i for i in cat.search(collections=["modis-13A1-061"], bbox=[W, N - NY * RES, W + NX * RES, N],
                                   datetime=f"{y}-05-01/{y}-11-30").items()
             if i.properties.get("platform") == "terra" and int(i.properties["start_datetime"][5:7]) in MONTHS]
    s = np.zeros((len(MONTHS), NY, NX), "float32"); c = np.zeros_like(s)
    with ThreadPoolExecutor(12) as ex:
        arrs = list(ex.map(lambda i: read(i.assets["500m_16_days_NDVI"].href), items))
    failed = 0
    for i, a in zip(items, arrs):
        if a is None: failed += 1; continue
        m = MONTHS.index(int(i.properties["start_datetime"][5:7])); ok = ~np.isnan(a)
        s[m][ok] += a[ok]; c[m][ok] += 1
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan).astype("float32")
    np.save(OUT / f"ndvi_{y}.npy", mean)
    dates = sorted({i.properties["start_datetime"][:10] for i in items})
    print(y, "items", len(items), "failed", failed, "composites", len(dates), "valid share", float((c > 0).mean().round(3)), flush=True)
    (OUT / f"ndvi_{y}_composites.txt").write_text("\n".join(dates))


if __name__ == "__main__":
    ys = [int(a) for a in sys.argv[1:]] or range(2001, 2021)
    for y in ys:
        if not (OUT / f"ndvi_{y}.npy").exists(): year(y)
