"""Build the kharif rice yield table, 2001 to 2020, and match districts to GADM 4.1.

Year convention: the source labels seasons by crop year, for example 2019-2020.
I use the first year (2019) as the monsoon year, because kharif rice is sown and
grown from June to November of that year.
"""
from pathlib import Path
import json, re
import pandas as pd
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
norm = lambda s: re.sub(r"[^a-z]", "", str(s).lower().replace("&", "and"))

# Renamed districts that fuzzy matching cannot catch. Assigned by hand and flagged
# as "manual rename" in the match table. Districts created by splitting an older
# district after the GADM 4.1 boundaries were drawn are NOT mapped. They stay unmatched.
RENAMES = {
    ("Karnataka", "Mysuru"): "Mysore", ("Karnataka", "Shivamogga"): "Shimoga", ("Karnataka", "Vijayapura"): "Bijapur",
    ("Karnataka", "Belagavi"): "Belgaum", ("Karnataka", "Ballari"): "Bellary", ("Karnataka", "Kalaburagi"): "Gulbarga",
    ("Karnataka", "Bengaluru Rural"): "BangaloreRural",
    ("Madhya Pradesh", "Khandwa (East Nimar)"): "EastNimar", ("Madhya Pradesh", "Khargone (West Nimar)"): "WestNimar",
    ("Madhya Pradesh", "Narmadapuram"): "Hoshangabad",
    ("Maharashtra", "Ahilyanagar"): "Ahmadnagar", ("Maharashtra", "Chhatrapati Sambhajinagar"): "Aurangabad",
    ("Maharashtra", "Dharashiv"): "Osmanabad", ("Maharashtra", "Raigad"): "Raigarh",
    ("Mizoram", "Siaha"): "Saiha",
    ("Odisha", "Balasore"): "Baleshwar", ("Odisha", "Boudh"): "Bauda", ("Odisha", "Deogarh"): "Debagarh",
    ("Odisha", "Keonjhar"): "Kendujhar", ("Odisha", "Sonepur"): "Subarnapur",
    ("Punjab", "Ferozepur"): "Firozpur", ("Punjab", "S.A.S Nagar"): "SahibzadaAjitSinghNagar",
    ("Punjab", "Sri Muktsar Sahib"): "Muktsar", ("Rajasthan", "Dholpur"): "Dhaulpur",
    ("Sikkim", "Gangtok"): "EastSikkim", ("Sikkim", "Gyalshing"): "WestSikkim", ("Sikkim", "Mangan"): "NorthSikkim",
    ("Sikkim", "Namchi"): "SouthSikkim",
    ("Haryana", "Gurugram"): "Gurgaon", ("Haryana", "Nuh"): "Mewat",
    ("Andhra Pradesh", "Ananthapuramu"): "Anantapur", ("Andhra Pradesh", "Y.S.R. Kadapa"): "Y.S.R.",
    ("Andhra Pradesh", "Sri Potti Sriramulu Nellore"): "Nellore",
    ("Jharkhand", "East Singhbum"): "PurbiSinghbhum", ("Jharkhand", "West Singhbhum"): "PashchimiSinghbhum",
    ("Chhattisgarh", "Balodabazar-Bhatapara"): "BalodaBazar", ("Chhattisgarh", "Korea"): "Koriya",
    ("Uttar Pradesh", "Bhadohi"): "SantRaviDasNagar", ("Uttarakhand", "Pauri Garhwal"): "Garhwal",
    ("Uttar Pradesh", "Ayodhya"): "Faizabad", ("Uttar Pradesh", "Prayagraj"): "Allahabad",
    ("Chhattisgarh", "Balrampur-Ramanujganj"): "Balrampur", ("Chhattisgarh", "Dakshin Bastar Dantewada"): "Dantewada",
    ("Andaman And Nicobar Islands", "Nicobars"): "NicobarIslands", ("Karnataka", "Bengaluru Urban"): "Bangalore",
    ("Jammu And Kashmir", "Shopian"): "Shupiyan", ("Jammu And Kashmir", "Budgam"): "Badgam",
}
# Fuzzy matches above the threshold that are wrong: a new district matched to an unrelated one.
REJECT = {("Telangana", "Sangareddy")}

STATE_ALIAS = {
    "andamanandnicobarislands": ["andamanandnicobar"],  # source state -> GADM 4.1 NAME_1 (normalised)
    "thedadraandnagarhavelianddamananddiu": ["dadraandnagarhaveli", "damananddiu"],
    "ladakh": ["jammuandkashmir"], "telangana": ["telangana"], "delhi": ["nctofdelhi"],
}

apy = pd.read_csv(RAW / "apy_india_data_portal.csv", low_memory=False)
r = apy[(apy.crop_name.str.strip().str.lower() == "rice") & (apy.season == "Kharif")].copy()
r["year"] = r["year"].str[:4].astype(int)
r = r[r.year.between(2001, 2020)]
n_raw = len(r)
r = r[(r.area > 0) & r.production.notna()].copy()
r["yield_t_ha"] = r.production / r.area          # recomputed from production and area
r = r[r.yield_t_ha > 0]
r = (r.groupby(["state_name", "district_name", "year"], as_index=False)
       .agg(area_ha=("area", "sum"), production_t=("production", "sum")))
r["yield_t_ha"] = r.production_t / r.area_ha

gj = json.load(open(RAW / "gadm41_IND_2.json"))
gadm = pd.DataFrame([f["properties"] for f in gj["features"]])[["GID_2", "NAME_1", "NAME_2", "VARNAME_2"]]
gadm["s"], gadm["d"] = gadm.NAME_1.map(norm), gadm.NAME_2.map(norm)

rows = []
for (st, di), _ in r.groupby(["state_name", "district_name"]):
    s = norm(st); cands = gadm[gadm.s.isin(STATE_ALIAS.get(s, [s]))]
    if cands.empty:
        rows.append(dict(state_name=st, district_name=di, GID_2=None, gadm_state=None, gadm_district=None, score=0, method="no state")); continue
    names = {}
    for _, g in cands.iterrows():
        names[g.d] = g
        for v in str(g.VARNAME_2).split("|"):
            if v and v != "NA": names.setdefault(norm(v), g)
    if (st, di) in RENAMES:
        g = cands[cands.NAME_2 == RENAMES[(st, di)]]
        assert len(g) == 1, (st, di, RENAMES[(st, di)])
        g = g.iloc[0]
        rows.append(dict(state_name=st, district_name=di, GID_2=g.GID_2, gadm_state=g.NAME_1, gadm_district=g.NAME_2,
                         score=100.0, method="manual rename")); continue
    best = process.extractOne(norm(di), list(names), scorer=fuzz.ratio)
    g = names[best[0]]
    rows.append(dict(state_name=st, district_name=di, GID_2=g.GID_2, gadm_state=g.NAME_1, gadm_district=g.NAME_2,
                     score=round(best[1], 1), method="exact" if best[1] == 100 else "fuzzy"))
m = pd.DataFrame(rows)
m["accepted"] = (m.score >= 85) & ~m.apply(lambda x: (x.state_name, x.district_name) in REJECT, axis=1)
m.loc[~m.accepted, ["GID_2", "gadm_state", "gadm_district"]] = None
m.to_csv(OUT / "district_match_table.csv", index=False)

y = r.merge(m[m.accepted][["state_name", "district_name", "GID_2"]], on=["state_name", "district_name"])
# two source districts can map to one GADM district (district splits): pool them
y = y.groupby(["GID_2", "year"], as_index=False).agg(area_ha=("area_ha", "sum"), production_t=("production_t", "sum"))
y["yield_t_ha"] = y.production_t / y.area_ha
mu, sd = y.yield_t_ha.mean(), y.yield_t_ha.std()
y["outlier_3sd"] = (y.yield_t_ha - mu).abs() > 3 * sd
y = y.merge(gadm[["GID_2", "NAME_1", "NAME_2"]], on="GID_2")
y.to_csv(OUT / "yield_kharif_rice_2001_2020.csv", index=False)
summary = dict(rows_source=n_raw, source_districts=len(m), matched=int(m.accepted.sum()), exact=int((m.method == "exact").sum()),
               unmatched=int((~m.accepted).sum()), gadm_districts=y.GID_2.nunique(), district_years=len(y),
               outliers=int(y.outlier_3sd.sum()), mean=round(mu, 3), sd=round(sd, 3),
               train_rows=int(((y.year <= 2018) & ~y.outlier_3sd).sum()), test_rows=int(((y.year >= 2019) & ~y.outlier_3sd).sum()))
pd.Series(summary).to_csv(ROOT / "results" / "yield_table_summary.csv", header=["value"])
print(summary)
print(m[~m.accepted].groupby("state_name").district_name.apply(list).to_string())
