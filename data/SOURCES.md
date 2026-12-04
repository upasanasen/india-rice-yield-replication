# Sources and licence notes

All files were accessed on 4 December 2026. Raw files are not stored in this repository.

| Raw file expected in data/raw | Content | Source | Licence note |
|---|---|---|---|
| apy_india_data_portal.csv | District area, production and yield, all crops, 1997-98 to 2022-23 | India Data Portal, "Crop Wise Area Production Yield". Original source: Directorate of Economics and Statistics, Ministry of Agriculture and Farmers Welfare. https://ckandev.indiadataportal.com/dataset/area-production-yield-apy | Open Data Commons Attribution License, as stated on the portal |
| gadm41_IND_2.json | District boundaries | GADM 4.1. https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IND_2.json.zip | Free for academic and non-commercial use. Redistribution is not allowed, so the file is not included. |
| CROPGRIDSv1.08_rice.nc | Rice harvested and crop area, 0.05 degree | CROPGRIDS v1.08, Figshare. https://doi.org/10.6084/m9.figshare.22491997 | See the Figshare record |
| era5_monthly_india_2001_2020.nc | Six ERA5 variables, monthly means | Copernicus Climate Data Store. See scripts/02_era5_request.md | CC-BY 4.0. Contains modified Copernicus Climate Change Service information 2026. |
| (read online by 03_ndvi.py) | MOD13A1 v6.1 NDVI | Microsoft Planetary Computer, collection modis-13A1-061. Original source: NASA LP DAAC. | NASA data are open |

## Processed files in this repository

| File | Content |
|---|---|
| processed/yield_kharif_rice_2001_2020.csv | One row per GADM district and year, with the outlier flag |
| processed/district_match_table.csv | Every source district, its GADM match, score and method |
| processed/model_table.csv | Yield plus the 49 features |
| processed/rice_cells_per_district.csv | Number of 0.05 degree rice cells per district |
