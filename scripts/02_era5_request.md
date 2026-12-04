# ERA5 request

Dataset: ERA5 monthly averaged data on single levels from 1940 to present
(`reanalysis-era5-single-levels-monthly-means`), Copernicus Climate Data Store.
Requested on 4 December 2026. The request needs a free CDS account and acceptance of the CC-BY licence.

```python
import cdsapi

dataset = "reanalysis-era5-single-levels-monthly-means"
request = {
    "product_type": ["monthly_averaged_reanalysis"],
    "variable": [
        "2m_temperature", "surface_pressure", "total_precipitation",
        "potential_evaporation", "volumetric_soil_water_layer_1",
        "leaf_area_index_low_vegetation",
    ],
    "year": [str(y) for y in range(2001, 2021)],
    "month": ["05", "06", "07", "08", "09", "10", "11"],
    "time": ["00:00"],
    "data_format": "netcdf",
    "download_format": "unarchived",
    "area": [38, 67, 6, 98],
}
cdsapi.Client().retrieve(dataset, request).download()
```

The download is a zip with two NetCDF files, one for accumulated variables (tp, pev)
and one for the rest. Their time stamps differ by six hours. I set both to the first
day of the month, merge them, and save `data/raw/era5_monthly_india_2001_2020.nc`.
