"""Towns of the model domain (Callejón de Huaylas and Conchucos, Áncash).

Coordinates are approximate town centres (about ±1 km), enough to pick the 3-km pixel. The model's
own pixels (and their DEM altitude) around each town give the altitude bands of its fields.
"""
from __future__ import annotations

import numpy as np

# (name, province, lat, lon, kind) — kind: "pueblo" (farm/household alerts) or "montaña" (trailheads)
PLACES = [
    ("Huaraz", "Huaraz", -9.527, -77.528, "pueblo"),
    ("Jangas", "Huaraz", -9.400, -77.578, "pueblo"),
    ("Pira", "Huaraz", -9.582, -77.708, "pueblo"),
    ("Recuay", "Recuay", -9.722, -77.456, "pueblo"),
    ("Cátac", "Recuay", -9.800, -77.428, "pueblo"),
    ("Aija", "Aija", -9.782, -77.611, "pueblo"),
    ("Chiquián", "Bolognesi", -10.152, -77.158, "pueblo"),
    ("Marcará", "Carhuaz", -9.322, -77.596, "pueblo"),
    ("Carhuaz", "Carhuaz", -9.282, -77.646, "pueblo"),
    ("Mancos", "Yungay", -9.190, -77.716, "pueblo"),
    ("Yungay", "Yungay", -9.139, -77.745, "pueblo"),
    ("Caraz", "Huaylas", -9.048, -77.810, "pueblo"),
    ("Huaylas", "Huaylas", -8.872, -77.894, "pueblo"),
    ("Corongo", "Corongo", -8.569, -77.898, "pueblo"),
    ("Sihuas", "Sihuas", -8.555, -77.631, "pueblo"),
    ("Pomabamba", "Pomabamba", -8.820, -77.460, "pueblo"),
    ("Piscobamba", "Mariscal Luzuriaga", -8.862, -77.358, "pueblo"),
    ("San Luis", "Carlos F. Fitzcarrald", -9.093, -77.329, "pueblo"),
    ("Chacas", "Asunción", -9.162, -77.366, "pueblo"),
    ("Huari", "Huari", -9.347, -77.171, "pueblo"),
    ("Chavín de Huántar", "Huari", -9.587, -77.177, "pueblo"),
    ("Conococha", "Recuay", -10.120, -77.290, "pueblo"),
    ("Llanganuco (Laguna 69)", "Yungay", -9.070, -77.640, "montaña"),
    ("Pastoruri", "Recuay", -9.920, -77.190, "montaña"),
    ("Ishinca (campamento base)", "Huaraz", -9.390, -77.440, "montaña"),
]

BAND_STEP = 500          # m
RADIUS_KM = 10.0
FARM_TOP = 4500          # m: above this there are glaciers and rock, not fields or herds


def _km(lat0, lon0, lat, lon):
    return np.hypot((lat - lat0) * 111.0, (lon - lon0) * 111.0 * np.cos(np.deg2rad(lat0)))


def locate(static: dict, places=PLACES, radius_km: float = RADIUS_KM) -> list[dict]:
    """Nearest pixel and altitude bands (pixels within `radius_km`) for each place."""
    lat, lon = np.meshgrid(static["wrf_lats"], static["wrf_lons"], indexing="ij")
    dem = static["dem"]
    out = []
    for name, prov, la, lo, kind in places:
        d = _km(la, lo, lat, lon)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        near = d <= radius_km
        bands = []
        top = FARM_TOP if kind == "pueblo" else 7000
        for z0 in range(0, top, BAND_STEP):
            m = near & (dem >= z0) & (dem < z0 + BAND_STEP)
            if m.any():
                bands.append({"band": f"entre {z0:,} y {z0 + BAND_STEP:,} m".replace(",", " "), "z0": z0,
                              "pixels": np.argwhere(m).tolist()})
        out.append({"name": name, "province": prov, "lat": la, "lon": lo, "kind": kind,
                    "pixel": [int(i), int(j)], "alt": int(round(float(dem[i, j]))),
                    "dist_km": round(float(d[i, j]), 1), "bands": bands})
    return out
