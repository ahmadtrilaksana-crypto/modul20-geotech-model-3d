"""
Generator & Pengelola Data Bor Geoteknik (125 Titik Bor Asli + 200 Titik Bor Berlapis)
Modul 20 - Geotech Model Builder 3D (Trilaksana Mining Suite)
"""

import os
import numpy as np
import pandas as pd


def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def build_geotech_log_from_litho(litho_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Membangun log geoteknik realistis (TCR, RQD, UCS, Joint Spacing, Joint Condition, Groundwater)
    yang selaras dengan interval dan domain litologi dari data bor yang ada.
    """
    rng = np.random.default_rng(seed)
    litho_df = _normalize_cols(litho_df)

    # Profil geoteknik per litologi: (tcr_mean, rqd_mean, rqd_std, ucs_mean, ucs_std, js_mean, jcond_choices, gw_choices)
    profiles = {
        "WASTE": (88.0, 52.0, 12.0, 28.0, 7.0, 0.25, ["Slightly rough, separation <1mm", "Slickensided / soft gouge"], ["Damp", "Wet"]),
        "ORE": (82.0, 40.0, 10.0, 18.0, 5.0, 0.16, ["Slightly rough, separation <1mm", "Slickensided / soft gouge"], ["Wet", "Dripping"]),
        "BZ": (94.0, 74.0, 9.0, 62.0, 14.0, 0.52, ["Very rough, unweathered", "Slightly rough, separation <1mm"], ["Completely dry", "Damp"]),
        "TOPSOIL": (55.0, 12.0, 5.0, 2.5, 0.8, 0.05, ["Soft gouge >5mm"], ["Damp", "Wet"]),
        "SOIL/CLAY": (62.0, 16.0, 6.0, 4.0, 1.2, 0.06, ["Soft gouge >5mm"], ["Wet", "Dripping"]),
        "ANDESIT LAPUK": (85.0, 46.0, 11.0, 26.0, 6.5, 0.22, ["Slightly rough, separation <1mm", "Slightly rough, separation >1mm"], ["Damp", "Wet"]),
        "ANDESIT SEGAR": (96.0, 82.0, 8.0, 88.0, 16.0, 0.68, ["Very rough, unweathered", "Slightly rough, separation <1mm"], ["Completely dry", "Damp"]),
        "KUARSA": (92.0, 68.0, 10.0, 105.0, 18.0, 0.40, ["Slightly rough, separation <1mm", "Very rough, unweathered"], ["Damp", "Wet"]),
    }

    rows = []
    for _, r in litho_df.iterrows():
        bhid = r["BHID"]
        f_m = float(r["From"])
        t_m = float(r["To"])
        lith = str(r["LITOLOGI"]).strip()
        prof = profiles.get(lith.upper(), (85.0, 55.0, 12.0, 35.0, 10.0, 0.30, ["Slightly rough, separation <1mm"], ["Damp"]))

        depth_factor = min(1.18, 0.88 + 0.012 * ((f_m + t_m) * 0.5))
        tcr = float(np.clip(rng.normal(prof[0], 5.0) * min(1.05, depth_factor), 25.0, 100.0))
        rqd = float(np.clip(rng.normal(prof[1], prof[2]) * depth_factor, 5.0, min(tcr, 98.0)))
        ucs = float(np.clip(rng.normal(prof[3], prof[4]) * depth_factor, 1.0, 180.0))
        js = float(np.clip(rng.normal(prof[5], prof[5] * 0.28) * depth_factor, 0.04, 2.2))
        jc = str(rng.choice(prof[6]))
        gw = str(rng.choice(prof[7]))

        rows.append({
            "BHID": bhid,
            "From": round(f_m, 2),
            "To": round(t_m, 2),
            "TCR_pct": round(tcr, 1),
            "RQD_pct": round(rqd, 1),
            "UCS_MPa": round(ucs, 2),
            "Joint_Spacing_m": round(js, 3),
            "Joint_Condition": jc,
            "Groundwater_Cond": gw,
        })

    return pd.DataFrame(rows)


def prepare_125_sample_dataset(target_dir: str) -> dict:
    """
    Memuat 125 titik bor asli beserta GEOTECH_LOG.csv dari target_dir (kompatibel lokal & Streamlit Cloud).
    Jika target_dir belum lengkap di lokal, menyalin dari folder Modul 01 terlebih dahulu.
    """
    os.makedirs(target_dir, exist_ok=True)
    src_dir = r"c:\00_Documents\Software\991_Modul01_BlockModel_Cloud\Sample_Data"

    c_path = os.path.join(target_dir, "COLLAR.csv")
    s_path = os.path.join(target_dir, "SURVEY.csv")
    l_path = os.path.join(target_dir, "LITOLOGI.csv")
    g_path = os.path.join(target_dir, "GEOTECH_LOG.csv")

    if os.path.exists(c_path) and os.path.exists(s_path) and os.path.exists(l_path):
        collar = _normalize_cols(pd.read_csv(c_path))
        survey = _normalize_cols(pd.read_csv(s_path))
        litho = _normalize_cols(pd.read_csv(l_path))
    else:
        collar = _normalize_cols(pd.read_csv(os.path.join(src_dir, "COLLAR.csv")))
        survey = _normalize_cols(pd.read_csv(os.path.join(src_dir, "SURVEY.csv")))
        litho = _normalize_cols(pd.read_csv(os.path.join(src_dir, "LITOLOGI.csv")))
        collar.to_csv(c_path, index=False)
        survey.to_csv(s_path, index=False)
        litho.to_csv(l_path, index=False)

    if not os.path.exists(g_path):
        geotech = build_geotech_log_from_litho(litho, seed=42)
        geotech.to_csv(g_path, index=False)
    else:
        geotech = _normalize_cols(pd.read_csv(g_path))

    return {"collar": collar, "survey": survey, "lithology": litho, "geotech": geotech}


def generate_layered_200_drillholes(seed: int = 101) -> dict:
    """
    Generator 200 titik bor geoteknik berlapis (Topsoil, Soil/Clay, Andesit Lapuk, Andesit Segar, Kuarsa)
    untuk simulasi lereng/batuan keras 3D Implisit.
    """
    rng = np.random.default_rng(seed)
    xs = np.linspace(1000.0, 1450.0, 16)
    ys = np.linspace(2000.0, 2380.0, 13)
    grid_x, grid_y = np.meshgrid(xs, ys)
    pts_x = grid_x.ravel()[:200] + rng.uniform(-12.0, 12.0, 200)
    pts_y = grid_y.ravel()[:200] + rng.uniform(-12.0, 12.0, 200)

    collar_rows, survey_rows, litho_rows = [], [], []
    for i in range(200):
        bhid = f"GT-{i+1:03d}"
        x, y = float(pts_x[i]), float(pts_y[i])
        # Topografi lereng alami (tinggi di Timur, landai ke Barat)
        z = round(140.0 + 0.09 * (x - 1000.0) + 6.0 * np.sin((y - 2000.0) / 90.0) + rng.normal(0, 1.2), 2)
        depth = round(float(rng.uniform(35.0, 55.0)), 1)
        az = round(float(rng.uniform(0, 360)), 1)
        dip = round(float(rng.choice([-90.0, -75.0, -65.0], p=[0.6, 0.25, 0.15])), 1)

        collar_rows.append({"BHID": bhid, "X": round(x, 2), "Y": round(y, 2), "Z": z, "DEPTH": depth})
        survey_rows.append({"BHID": bhid, "DEPTH": 0.0, "AZIMUTH": az, "DIP": dip})
        survey_rows.append({"BHID": bhid, "DEPTH": depth, "AZIMUTH": az, "DIP": dip})

        # Batas lapisan geologi bergelombang
        t_top = round(float(rng.uniform(1.0, 2.5)), 1)
        t_soil = round(t_top + float(rng.uniform(3.0, 6.0)), 1)
        t_weath = round(t_soil + float(rng.uniform(7.0, 13.0) + 0.015 * (x - 1000.0)), 1)
        vein_center = 24.0 + 0.03 * (x - 1200.0) + 0.02 * (y - 2180.0)
        has_vein = abs(x - 1225.0) < 95.0

        cur = 0.0
        step = 2.0
        while cur < depth - 0.1:
            nxt = min(depth, round(cur + step, 2))
            mid = 0.5 * (cur + nxt)
            if mid <= t_top:
                lith = "Topsoil"
            elif mid <= t_soil:
                lith = "Soil/Clay"
            elif has_vein and abs(mid - vein_center) <= 3.0:
                lith = "Kuarsa"
            elif mid <= t_weath:
                lith = "Andesit Lapuk"
            else:
                lith = "Andesit Segar"
            litho_rows.append({"BHID": bhid, "From": cur, "To": nxt, "LITOLOGI": lith})
            cur = nxt

    collar_df = pd.DataFrame(collar_rows)
    survey_df = pd.DataFrame(survey_rows)
    litho_df = pd.DataFrame(litho_rows)
    geotech_df = build_geotech_log_from_litho(litho_df, seed=seed + 7)
    return {"collar": collar_df, "survey": survey_df, "lithology": litho_df, "geotech": geotech_df}
