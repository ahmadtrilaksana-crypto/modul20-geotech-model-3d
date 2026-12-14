"""
=============================================================================
MODUL 20: ENGINE PEMODELAN GEOTEKNIK 3D (LEAPFROG-STYLE)
Clean-room implementation:
- Desurvey lubang bor 3D (Collar + Survey + Lithology + Geotech Log)
- Klasifikasi Massa Batuan: RQD (%), RMR (Bieniawski 1989), GSI
- Konversi Hoek-Brown -> Mohr-Coulomb (c, phi, E, gamma, UCS)
- Pemodelan Solid & Wireframe 3D: Implicit RBF + Marching Cubes & Indicator IDW/NN
- Block Model Geoteknik 3D terdomain: Domained IDW & Ordinary Kriging 3D
- Ekspor: CSV Block Model, OBJ, STL, DXF (3DFACE), & Laporan HTML/PDF
=============================================================================
"""

import math
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator
from scipy.spatial import cKDTree
from skimage.measure import find_contours, marching_cubes


DEFAULT_LITHOLOGY_PROPERTIES = pd.DataFrame([
    {"Litologi": "WASTE", "Density_kNm3": 21.5, "mi": 10.0, "Disturbance_D": 0.7, "Default_UCS_MPa": 28.0, "Default_c_kPa": 140.0, "Default_phi_deg": 28.0, "Default_E_GPa": 3.5},
    {"Litologi": "ORE", "Density_kNm3": 19.8, "mi": 8.0, "Disturbance_D": 0.7, "Default_UCS_MPa": 18.0, "Default_c_kPa": 95.0, "Default_phi_deg": 24.5, "Default_E_GPa": 2.1},
    {"Litologi": "BZ", "Density_kNm3": 26.2, "mi": 19.0, "Disturbance_D": 0.5, "Default_UCS_MPa": 62.0, "Default_c_kPa": 420.0, "Default_phi_deg": 39.0, "Default_E_GPa": 14.5},
    {"Litologi": "Topsoil", "Density_kNm3": 17.5, "mi": 5.0, "Disturbance_D": 0.8, "Default_UCS_MPa": 2.5, "Default_c_kPa": 22.0, "Default_phi_deg": 20.0, "Default_E_GPa": 0.15},
    {"Litologi": "Soil/Clay", "Density_kNm3": 18.5, "mi": 6.0, "Disturbance_D": 0.8, "Default_UCS_MPa": 4.0, "Default_c_kPa": 35.0, "Default_phi_deg": 22.0, "Default_E_GPa": 0.30},
    {"Litologi": "Andesit Lapuk", "Density_kNm3": 23.0, "mi": 14.0, "Disturbance_D": 0.7, "Default_UCS_MPa": 26.0, "Default_c_kPa": 165.0, "Default_phi_deg": 31.0, "Default_E_GPa": 4.2},
    {"Litologi": "Andesit Segar", "Density_kNm3": 26.8, "mi": 25.0, "Disturbance_D": 0.4, "Default_UCS_MPa": 88.0, "Default_c_kPa": 680.0, "Default_phi_deg": 44.0, "Default_E_GPa": 22.0},
    {"Litologi": "Kuarsa", "Density_kNm3": 26.5, "mi": 20.0, "Disturbance_D": 0.5, "Default_UCS_MPa": 105.0, "Default_c_kPa": 520.0, "Default_phi_deg": 41.0, "Default_E_GPa": 18.0},
])


def _rmr89_ucs_rating(ucs: float) -> float:
    if ucs >= 250.0:
        return 15.0
    if ucs >= 100.0:
        return 12.0
    if ucs >= 50.0:
        return 7.0
    if ucs >= 25.0:
        return 4.0
    if ucs >= 5.0:
        return 2.0
    if ucs >= 1.0:
        return 1.0
    return 0.0


def _rmr89_rqd_rating(rqd: float) -> float:
    if rqd >= 90.0:
        return 20.0
    if rqd >= 75.0:
        return 17.0
    if rqd >= 50.0:
        return 13.0
    if rqd >= 25.0:
        return 8.0
    return 3.0


def _rmr89_spacing_rating(js: float) -> float:
    if js >= 2.0:
        return 20.0
    if js >= 0.6:
        return 15.0
    if js >= 0.2:
        return 10.0
    if js >= 0.06:
        return 8.0
    return 5.0


def _rmr89_joint_cond_rating(jc_val) -> float:
    try:
        num = float(jc_val)
        if not math.isnan(num):
            return float(np.clip(num, 0.0, 30.0))
    except (TypeError, ValueError):
        pass
    s = str(jc_val).strip().lower()
    if "very rough" in s or "unweathered" in s:
        return 30.0
    if "slightly rough" in s and "<1mm" in s:
        return 25.0
    if "slightly rough" in s and ">1mm" in s:
        return 20.0
    if "slickensided" in s or "soft gouge" in s:
        if ">5mm" in s:
            return 0.0
        return 10.0
    return 18.0


def _rmr89_groundwater_rating(gw_val) -> float:
    try:
        num = float(gw_val)
        if not math.isnan(num):
            return float(np.clip(num, 0.0, 15.0))
    except (TypeError, ValueError):
        pass
    s = str(gw_val).strip().lower()
    if "completely dry" in s or "dry" in s:
        return 15.0
    if "damp" in s:
        return 10.0
    if "wet" in s:
        return 7.0
    if "dripping" in s:
        return 4.0
    return 0.0


def _rmr_class_label(rmr: float) -> str:
    if rmr >= 81.0:
        return "Class I (Very Good Rock)"
    if rmr >= 61.0:
        return "Class II (Good Rock)"
    if rmr >= 41.0:
        return "Class III (Fair Rock)"
    if rmr >= 21.0:
        return "Class IV (Poor Rock)"
    return "Class V (Very Poor Rock)"


def hoek_brown_to_mohr_coulomb(
    ucs_mpa: float, gsi: float, mi: float = 15.0, d_factor: float = 0.7, gamma_knm3: float = 24.0, slope_h_m: float = 60.0
) -> tuple:
    """
    Konversi Generalized Hoek-Brown -> ekuivalen Mohr-Coulomb (c_kPa, phi_deg) & Modulus Em (GPa)
    berdasarkan formulasi Hoek, Carranza-Torres & Corkum (2002) & Hoek-Diederichs (2006).
    """
    sci = max(1.0, float(ucs_mpa))
    gsi_c = float(np.clip(gsi, 5.0, 95.0))
    d_c = float(np.clip(d_factor, 0.0, 1.0))
    mi_c = max(2.0, float(mi))

    mb = mi_c * math.exp((gsi_c - 100.0) / (28.0 - 14.0 * d_c))
    s_hb = math.exp((gsi_c - 100.0) / (9.0 - 3.0 * d_c))
    a_hb = 0.5 + (1.0 / 6.0) * (math.exp(-gsi_c / 15.0) - math.exp(-20.0 / 3.0))

    # Estimasi sigma_cm & sigma_3max untuk lereng setinggi slope_h_m
    sigma_cm = sci * ((mb + 4.0 * s_hb - a_hb * (mb - 8.0 * s_hb)) * ((mb / 4.0 + s_hb) ** (a_hb - 1.0))) / (2.0 * (1.0 + a_hb) * (2.0 + a_hb))
    sigma_cm = max(0.05, sigma_cm)
    gamma_mnm3 = gamma_knm3 / 1000.0
    sigma_3max = max(0.02, 0.72 * sigma_cm * ((sigma_cm / max(0.01, gamma_mnm3 * slope_h_m)) ** (-0.91)))
    sigma_3n = min(0.5, sigma_3max / sci)

    num_phi = 6.0 * a_hb * mb * ((s_hb + mb * sigma_3n) ** (a_hb - 1.0))
    den_phi = 2.0 * (1.0 + a_hb) * (2.0 + a_hb) + num_phi
    sin_phi = np.clip(num_phi / max(den_phi, 1e-9), 0.15, 0.88)
    phi_deg = math.degrees(math.asin(sin_phi))

    num_c = sci * ((1.0 + 2.0 * a_hb) * s_hb + (1.0 - a_hb) * mb * sigma_3n) * ((s_hb + mb * sigma_3n) ** (a_hb - 1.0))
    den_c = (1.0 + a_hb) * (2.0 + a_hb) * math.sqrt(max(1e-9, 1.0 + num_phi / ((1.0 + a_hb) * (2.0 + a_hb))))
    c_mpa = max(0.008, num_c / max(den_c, 1e-9))
    c_kpa = c_mpa * 1000.0

    # Hoek & Diederichs (2006) simplified modulus (GPa)
    ei_gpa = max(0.15, 0.35 * sci)
    em_gpa = ei_gpa * (0.02 + (1.0 - d_c / 2.0) / (1.0 + math.exp((60.0 + 15.0 * d_c - gsi_c) / 11.0)))

    return round(c_kpa, 2), round(phi_deg, 2), round(em_gpa, 3)


def standardize_geotech_table(df: pd.DataFrame, table_type: str = "collar") -> pd.DataFrame:
    """
    Standardisasi nama kolom secara dinamis (tahan huruf besar/kecil, spasi, BOM, garis bawah, & alias CAD/GIS Universal).
    """
    if df is None or len(df.columns) == 0:
        return df
    out = df.copy()
    out.columns = [str(c).replace("\ufeff", "").strip() for c in out.columns]

    def _norm_key(s: str) -> str:
        return "".join(ch for ch in str(s).lower() if ch.isalnum())

    alias_groups = {
        "BHID": {"bhid", "holeid", "drillhole", "dhid", "hole", "id"},
    }
    if table_type == "collar":
        alias_groups.update({
            "X": {"x", "xc", "east", "easting", "coordx"},
            "Y": {"y", "yc", "north", "northing", "coordy"},
            "Z": {"z", "zc", "rl", "elev", "elevation", "coordz"},
            "DEPTH": {"depth", "maxdepth", "totaldepth", "td", "eoh"},
        })
    elif table_type == "survey":
        alias_groups.update({
            "DEPTH": {"depth", "at", "md", "distance", "dist", "length"},
            "AZIMUTH": {"azimuth", "azi", "az", "bearing", "brg"},
            "DIP": {"dip", "inclination", "incl", "plunge"},
        })
    elif table_type == "lithology":
        alias_groups.update({
            "From": {"from", "fromm", "depthfrom", "fr", "start"},
            "To": {"to", "tom", "depthto", "end"},
            "LITOLOGI": {"litologi", "lithology", "litho", "lith", "rock", "rocktype", "domain", "unit"},
        })
    elif table_type == "geotech":
        alias_groups.update({
            "From": {"from", "fromm", "depthfrom", "fr", "start"},
            "To": {"to", "tom", "depthto", "end"},
            "TCR_pct": {"tcrpct", "tcr", "corerecovery", "cr"},
            "RQD_pct": {"rqdpct", "rqd"},
            "UCS_MPa": {"ucsmpa", "ucs", "strength"},
            "Joint_Spacing_m": {"jointspacingm", "jointspacing", "spacing", "js", "discontinuityspacing"},
            "Joint_Condition": {"jointcondition", "jointcond", "jcond", "jc", "condition"},
            "Groundwater_Cond": {"groundwatercond", "groundwater", "gw", "water", "watercond"},
        })

    rename_map = {}
    used_targets = set()
    for col in out.columns:
        nk = _norm_key(col)
        for std_name, aliases in alias_groups.items():
            if std_name not in used_targets and nk in aliases:
                rename_map[col] = std_name
                used_targets.add(std_name)
                break
    return out.rename(columns=rename_map)


def desurvey_drillholes(
    collar_df: pd.DataFrame, survey_df: pd.DataFrame, litho_df: pd.DataFrame, geotech_df: pd.DataFrame = None
) -> pd.DataFrame:
    """
    Menghitung koordinat 3D (X, Y, Z) titik tengah setiap interval bor menggunakan desurvey tangensial seimbang.
    Menggabungkan Litologi & Geotech Log per interval.
    """
    c_df = standardize_geotech_table(collar_df, "collar")
    s_df = standardize_geotech_table(survey_df, "survey")
    l_df = standardize_geotech_table(litho_df, "lithology")

    collar_map = {}
    for _, r in c_df.iterrows():
        collar_map[str(r["BHID"]).strip()] = (float(r["X"]), float(r["Y"]), float(r["Z"]))

    survey_map = {}
    for _, r in s_df.iterrows():
        bh = str(r["BHID"]).strip()
        survey_map.setdefault(bh, []).append((float(r["DEPTH"]), float(r["AZIMUTH"]), float(r["DIP"])))
    for bh in survey_map:
        survey_map[bh].sort(key=lambda t: t[0])

    def _trace_xyz(bhid: str, md: float):
        x0, y0, z0 = collar_map.get(bhid, (0.0, 0.0, 0.0))
        svs = survey_map.get(bhid, [(0.0, 0.0, -90.0)])
        az, dip = svs[0][1], svs[0][2]
        for sd, saz, sdip in svs:
            if md <= sd:
                az, dip = saz, sdip
                break
            az, dip = saz, sdip
        az_r = math.radians(az)
        dip_r = math.radians(dip)
        horiz = md * math.cos(dip_r)
        dx = horiz * math.sin(az_r)
        dy = horiz * math.cos(az_r)
        dz = md * math.sin(dip_r)  # dip negatif ke bawah
        return x0 + dx, y0 + dy, z0 + dz

    gt_map = {}
    if geotech_df is not None and len(geotech_df) > 0:
        g_df = standardize_geotech_table(geotech_df, "geotech")
        for _, rg in g_df.iterrows():
            key = (str(rg["BHID"]).strip(), round(float(rg["From"]), 2), round(float(rg["To"]), 2))
            gt_map[key] = rg

    rows = []
    for _, r in l_df.iterrows():
        bh = str(r["BHID"]).strip()
        if bh not in collar_map:
            continue
        f_m = float(r["From"])
        t_m = float(r["To"])
        mid_m = 0.5 * (f_m + t_m)
        x, y, z = _trace_xyz(bh, mid_m)
        lith = str(r["LITOLOGI"]).strip()

        key = (bh, round(f_m, 2), round(t_m, 2))
        gt = gt_map.get(key)
        rows.append({
            "BHID": bh,
            "From": f_m,
            "To": t_m,
            "Length": max(0.01, t_m - f_m),
            "X": round(x, 3),
            "Y": round(y, 3),
            "Z": round(z, 3),
            "Litologi": lith,
            "TCR_pct": float(gt["TCR_pct"]) if gt is not None and "TCR_pct" in gt else np.nan,
            "RQD_pct": float(gt["RQD_pct"]) if gt is not None and "RQD_pct" in gt else np.nan,
            "UCS_MPa": float(gt["UCS_MPa"]) if gt is not None and "UCS_MPa" in gt else np.nan,
            "Joint_Spacing_m": float(gt["Joint_Spacing_m"]) if gt is not None and "Joint_Spacing_m" in gt else np.nan,
            "Joint_Condition": str(gt["Joint_Condition"]) if gt is not None and "Joint_Condition" in gt else "Slightly rough, separation <1mm",
            "Groundwater_Cond": str(gt["Groundwater_Cond"]) if gt is not None and "Groundwater_Cond" in gt else "Damp",
        })

    return pd.DataFrame(rows)


def compute_interval_geotech_properties(
    intervals_df: pd.DataFrame, lith_props_df: pd.DataFrame = None
) -> pd.DataFrame:
    """
    Menghitung RMR (Bieniawski 1989), GSI, dan parameter Hoek-Brown/Mohr-Coulomb (c, phi, E, gamma, UCS)
    untuk setiap interval bor.
    """
    df = intervals_df.copy()
    props_df = lith_props_df if lith_props_df is not None else DEFAULT_LITHOLOGY_PROPERTIES
    prop_lookup = {str(r["Litologi"]).strip().upper(): r for _, r in props_df.iterrows()}

    rmr_list, gsi_list, class_list = [], [], []
    c_list, phi_list, e_list, dens_list, ucs_out, rqd_out = [], [], [], [], [], []

    for _, r in df.iterrows():
        lith_u = str(r["Litologi"]).strip().upper()
        p_row = prop_lookup.get(lith_u, prop_lookup.get("WASTE"))

        ucs_v = float(r["UCS_MPa"]) if pd.notna(r["UCS_MPa"]) else float(p_row["Default_UCS_MPa"])
        rqd_v = float(r["RQD_pct"]) if pd.notna(r["RQD_pct"]) else 50.0
        js_v = float(r["Joint_Spacing_m"]) if pd.notna(r["Joint_Spacing_m"]) else 0.25
        mi_v = float(p_row["mi"])
        d_v = float(p_row["Disturbance_D"])
        gamma_v = float(p_row["Density_kNm3"])

        r1 = _rmr89_ucs_rating(ucs_v)
        r2 = _rmr89_rqd_rating(rqd_v)
        r3 = _rmr89_spacing_rating(js_v)
        r4 = _rmr89_joint_cond_rating(r.get("Joint_Condition", ""))
        r5 = _rmr89_groundwater_rating(r.get("Groundwater_Cond", ""))

        rmr89 = float(np.clip(r1 + r2 + r3 + r4 + r5, 5.0, 100.0))
        gsi = float(np.clip(rmr89 - 5.0, 5.0, 95.0))
        c_kpa, phi_deg, em_gpa = hoek_brown_to_mohr_coulomb(ucs_v, gsi, mi=mi_v, d_factor=d_v, gamma_knm3=gamma_v)

        rmr_list.append(round(rmr89, 1))
        gsi_list.append(round(gsi, 1))
        class_list.append(_rmr_class_label(rmr89))
        c_list.append(c_kpa)
        phi_list.append(phi_deg)
        e_list.append(em_gpa)
        dens_list.append(round(gamma_v / 9.81, 3))  # density t/m3
        ucs_out.append(round(ucs_v, 2))
        rqd_out.append(round(rqd_v, 1))

    df["RQD"] = rqd_out
    df["UCS"] = ucs_out
    df["RMR"] = rmr_list
    df["GSI"] = gsi_list
    df["RMR_Class"] = class_list
    df["c_kPa"] = c_list
    df["phi_deg"] = phi_list
    df["E_GPa"] = e_list
    df["density_tm3"] = dens_list
    return df


def composite_geotech_intervals(df_intervals: pd.DataFrame, comp_len: float = 2.0) -> pd.DataFrame:
    """
    Komposit data bor geoteknik per lubang & domain litologi berdasarkan panjang interval (length-weighted).
    """
    if comp_len <= 0:
        return df_intervals.copy()

    comp_rows = []
    num_cols = ["X", "Y", "Z", "RQD", "RMR", "GSI", "c_kPa", "phi_deg", "E_GPa", "density_tm3", "UCS"]
    for (bh, lith), grp in df_intervals.groupby(["BHID", "Litologi"], sort=False):
        grp = grp.sort_values("From").reset_index(drop=True)
        min_f = float(grp["From"].min())
        max_t = float(grp["To"].max())
        cur = min_f
        while cur < max_t - 1e-4:
            nxt = min(max_t, cur + comp_len)
            sub = grp[(grp["To"] > cur) & (grp["From"] < nxt)]
            if len(sub) > 0:
                w = np.maximum(0.01, np.minimum(sub["To"], nxt) - np.maximum(sub["From"], cur))
                row = {"BHID": bh, "Litologi": lith, "From": round(cur, 2), "To": round(nxt, 2), "Length": round(float(w.sum()), 2)}
                for nc in num_cols:
                    row[nc] = round(float(np.average(sub[nc].values, weights=w)), 3)
                comp_rows.append(row)
            cur = nxt
    return pd.DataFrame(comp_rows) if comp_rows else df_intervals.copy()


def build_lithology_solids_3d(
    intervals_df: pd.DataFrame, method: str = "Implicit RBF + Marching Cubes", grid_res: int = 28
) -> dict:
    """
    Membangun Wireframe & 3D Solid tertutup per domain litologi menggunakan:
    - 'Implicit RBF + Marching Cubes'
    - 'Indicator IDW (Discrete)'
    """
    pts = intervals_df[["X", "Y", "Z"]].values
    liths = intervals_df["Litologi"].astype(str).values
    unique_liths = list(dict.fromkeys(liths))

    x_min, y_min, z_min = pts.min(axis=0)
    x_max, y_max, z_max = pts.max(axis=0)
    dx_pad = max(5.0, (x_max - x_min) * 0.04)
    dy_pad = max(5.0, (y_max - y_min) * 0.04)
    dz_pad = max(2.0, (z_max - z_min) * 0.06)

    nx = int(grid_res)
    ny = int(grid_res)
    nz = max(14, int(grid_res * 0.65))

    xs = np.linspace(x_min - dx_pad, x_max + dx_pad, nx)
    ys = np.linspace(y_min - dy_pad, y_max + dy_pad, ny)
    zs = np.linspace(z_min - dz_pad, z_max + dz_pad, nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Subsample titik jika > 1800 agar RBF tetap cepat & hemat RAM
    if len(pts) > 1800:
        step = max(1, len(pts) // 1600)
        pts_fit = pts[::step]
        liths_fit = liths[::step]
    else:
        pts_fit = pts
        liths_fit = liths

    # Normalisasi koordinat ke [0, 1] untuk kestabilan numerik RBF
    scale = np.maximum(1.0, np.array([x_max - x_min, y_max - y_min, z_max - z_min]))
    origin = np.array([x_min, y_min, z_min])
    pts_norm = (pts_fit - origin) / scale
    grid_norm = (grid_pts - origin) / scale

    spacing = (xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0])
    voxel_vol = spacing[0] * spacing[1] * spacing[2]
    solids = {}

    tree_fit = cKDTree(pts_norm)

    for lith in unique_liths:
        indicator = np.where(liths_fit == lith, 1.0, -1.0)
        if np.sum(indicator > 0) < 4:
            continue

        if "RBF" in method:
            try:
                rbf = RBFInterpolator(pts_norm, indicator, kernel="thin_plate_spline", smoothing=0.08)
                field = rbf(grid_norm).reshape((nx, ny, nz))
            except Exception:
                dists, idxs = tree_fit.query(grid_norm, k=min(8, len(pts_norm)))
                w = 1.0 / np.maximum(dists, 1e-4) ** 2
                field = (np.sum(w * indicator[idxs], axis=1) / np.sum(w, axis=1)).reshape((nx, ny, nz))
        else:
            dists, idxs = tree_fit.query(grid_norm, k=min(6, len(pts_norm)))
            w = 1.0 / np.maximum(dists, 1e-4) ** 2
            field = (np.sum(w * indicator[idxs], axis=1) / np.sum(w, axis=1)).reshape((nx, ny, nz))

        # Tutup batas luar dengan padding negatif (-1.0) agar Marching Cubes menghasilkan solid tertutup (watertight)
        padded = np.pad(field, pad_width=1, mode="constant", constant_values=-1.0)
        if padded.max() <= 0.0 or padded.min() >= 0.0:
            continue

        try:
            verts_idx, faces, _, _ = marching_cubes(padded, level=0.0)
            # Konversi indeks grid (yang sudah di-pad 1 sel) kembali ke koordinat dunia nyata
            verts_world = np.zeros_like(verts_idx)
            verts_world[:, 0] = (xs[0] - spacing[0]) + verts_idx[:, 0] * spacing[0]
            verts_world[:, 1] = (ys[0] - spacing[1]) + verts_idx[:, 1] * spacing[1]
            verts_world[:, 2] = (zs[0] - spacing[2]) + verts_idx[:, 2] * spacing[2]

            vol_m3 = float(np.sum(field > 0.0) * voxel_vol)

            # Bangun jaring Surface DTM (atap solid) & garis kontur elevasi Z untuk wireframe yang rapi
            inside_mask = field > 0.0
            z_top = np.full((nx, ny), np.nan, dtype=float)
            for ix in range(nx):
                for iy in range(ny):
                    k_idxs = np.where(inside_mask[ix, iy, :])[0]
                    if len(k_idxs) > 0:
                        z_top[ix, iy] = zs[k_idxs[-1]]

            # Garis grid X & Y (Surface DTM Wireframe)
            dtm_x, dtm_y, dtm_z = [], [], []
            step_g = max(1, nx // 16)
            for ix in range(0, nx, step_g):
                for iy in range(ny):
                    if not np.isnan(z_top[ix, iy]):
                        dtm_x.append(float(xs[ix]))
                        dtm_y.append(float(ys[iy]))
                        dtm_z.append(float(z_top[ix, iy]))
                    elif len(dtm_x) > 0 and dtm_x[-1] is not None:
                        dtm_x.append(None); dtm_y.append(None); dtm_z.append(None)
                dtm_x.append(None); dtm_y.append(None); dtm_z.append(None)
            for iy in range(0, ny, step_g):
                for ix in range(nx):
                    if not np.isnan(z_top[ix, iy]):
                        dtm_x.append(float(xs[ix]))
                        dtm_y.append(float(ys[iy]))
                        dtm_z.append(float(z_top[ix, iy]))
                    elif len(dtm_x) > 0 and dtm_x[-1] is not None:
                        dtm_x.append(None); dtm_y.append(None); dtm_z.append(None)
                dtm_x.append(None); dtm_y.append(None); dtm_z.append(None)

            # Garis kontur elevasi (Z) pada permukaan DTM atap solid
            cnt_x, cnt_y, cnt_z = [], [], []
            valid_z = z_top[~np.isnan(z_top)]
            if len(valid_z) > 10 and (valid_z.max() - valid_z.min()) > 1.0:
                z_levels = np.linspace(valid_z.min() + 0.5, valid_z.max() - 0.5, 6)
                dx_g, dy_g = xs[1] - xs[0], ys[1] - ys[0]
                z_filled = np.where(np.isnan(z_top), valid_z.min() - 10.0, z_top)
                for zl in z_levels:
                    for c_pts in find_contours(z_filled, level=float(zl)):
                        if len(c_pts) >= 4:
                            for r_i, c_j in c_pts:
                                cnt_x.append(float(xs[0] + r_i * dx_g))
                                cnt_y.append(float(ys[0] + c_j * dy_g))
                                cnt_z.append(float(zl))
                            cnt_x.append(None); cnt_y.append(None); cnt_z.append(None)

            solids[lith] = {
                "verts": verts_world,
                "faces": faces,
                "volume_m3": round(vol_m3, 1),
                "n_triangles": int(len(faces)),
                "dtm_wire": (dtm_x, dtm_y, dtm_z),
                "contours": (cnt_x, cnt_y, cnt_z),
                "grid_axes": (xs, ys, zs),
                "field": field,
            }
        except Exception:
            continue

    return solids


def _ordinary_kriging_3d_local(src_pts_norm: np.ndarray, src_vals: np.ndarray, dst_pts_norm: np.ndarray, k_nbr: int = 10) -> np.ndarray:
    """
    Ordinary Kriging 3D lokal dengan model variogram sferis (nugget=0.05, sill=1.0, range=0.45).
    """
    tree = cKDTree(src_pts_norm)
    k = min(k_nbr, len(src_pts_norm))
    dists, idxs = tree.query(dst_pts_norm, k=k)
    if k == 1:
        return src_vals[idxs]

    rng_v = 0.45
    nugget = 0.05
    sill = 1.0

    def _cov(h):
        hr = np.minimum(h / rng_v, 1.0)
        gamma = np.where(h < 1e-8, 0.0, nugget + (sill - nugget) * (1.5 * hr - 0.5 * (hr ** 3)))
        return sill - gamma

    out = np.zeros(len(dst_pts_norm), dtype=float)
    for i in range(len(dst_pts_norm)):
        nb_idx = idxs[i]
        nb_pts = src_pts_norm[nb_idx]
        nb_vals = src_vals[nb_idx]
        if np.std(nb_vals) < 1e-6:
            out[i] = float(nb_vals[0])
            continue
        diff = nb_pts[:, None, :] - nb_pts[None, :, :]
        h_mat = np.linalg.norm(diff, axis=-1)
        c_mat = _cov(h_mat)

        A = np.ones((k + 1, k + 1), dtype=float)
        A[:k, :k] = c_mat + np.eye(k) * 1e-5
        A[k, k] = 0.0

        b = np.ones(k + 1, dtype=float)
        b[:k] = _cov(dists[i])
        try:
            w = np.linalg.solve(A, b)[:k]
            out[i] = float(np.dot(w, nb_vals))
        except Exception:
            w_idw = 1.0 / np.maximum(dists[i], 1e-4) ** 2
            out[i] = float(np.dot(w_idw, nb_vals) / np.sum(w_idw))
    return out


def build_geotech_block_model_3d(
    comp_df: pd.DataFrame,
    xinc: float = 25.0,
    yinc: float = 25.0,
    zinc: float = 4.0,
    interp_method: str = "Domained IDW 3D",
    solids: dict = None,
) -> pd.DataFrame:
    """
    Membangun Block Model Geoteknik 3D terdomain (XC, YC, ZC, XINC, YINC, ZINC, Litologi,
    RQD, RMR, RMR_Class, GSI, c, phi, density, E, UCS) yang mengisi penuh setiap "rumah" Solid 3D.
    """
    pts = comp_df[["X", "Y", "Z"]].values
    x_min, y_min, z_min = pts.min(axis=0)
    x_max, y_max, z_max = pts.max(axis=0)

    # Perluas batas grid hingga mencakup 100% tepi seluruh 3D Solid (jika tersedia)
    if solids:
        for s_data in solids.values():
            if "grid_axes" in s_data:
                s_xs, s_ys, s_zs = s_data["grid_axes"]
                x_min = min(x_min, float(s_xs[0]))
                x_max = max(x_max, float(s_xs[-1]))
                y_min = min(y_min, float(s_ys[0]))
                y_max = max(y_max, float(s_ys[-1]))
                z_min = min(z_min, float(s_zs[0]))
                z_max = max(z_max, float(s_zs[-1]))

    xs = np.arange(x_min + 0.5 * xinc, x_max + 0.5 * xinc, xinc)
    ys = np.arange(y_min + 0.5 * yinc, y_max + 0.5 * yinc, yinc)
    zs = np.arange(z_min + 0.5 * zinc, z_max + 0.5 * zinc, zinc)
    if len(xs) == 0:
        xs = np.array([0.5 * (x_min + x_max)])
    if len(ys) == 0:
        ys = np.array([0.5 * (y_min + y_max)])
    if len(zs) == 0:
        zs = np.array([0.5 * (z_min + z_max)])

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    b_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Normalisasi koordinat agar jarak Z tetap seimbang dengan X/Y
    scale = np.maximum(1.0, np.array([x_max - x_min, y_max - y_min, z_max - z_min]))
    origin = np.array([x_min, y_min, z_min])
    pts_norm = (pts - origin) / scale
    b_norm = (b_pts - origin) / scale

    # Tentukan blok yang berada di dalam "rumah" 3D Solid masing-masing litologi
    bm_lith = None
    if solids:
        lith_names = []
        score_cols = []
        for lith, s_data in solids.items():
            if "grid_axes" in s_data and "field" in s_data:
                s_xs, s_ys, s_zs = s_data["grid_axes"]
                rgi = RegularGridInterpolator((s_xs, s_ys, s_zs), s_data["field"], bounds_error=False, fill_value=-1.0)
                score_cols.append(rgi(b_pts))
                lith_names.append(lith)
        if score_cols:
            score_mat = np.column_stack(score_cols)
            best_idx = np.argmax(score_mat, axis=1)
            best_val = score_mat[np.arange(len(b_pts)), best_idx]
            mask_in_solid = best_val > 0.0
            if np.sum(mask_in_solid) >= 10:
                b_pts = b_pts[mask_in_solid]
                b_norm = b_norm[mask_in_solid]
                bm_lith = np.array([lith_names[i] for i in best_idx[mask_in_solid]], dtype=object)

    if bm_lith is None:
        tree_all = cKDTree(pts_norm)
        d_all, idx_nn = tree_all.query(b_norm, k=1)
        mask_valid = d_all <= 0.35
        if np.sum(mask_valid) < 10:
            mask_valid = np.ones(len(b_pts), dtype=bool)
        b_pts = b_pts[mask_valid]
        b_norm = b_norm[mask_valid]
        idx_nn = idx_nn[mask_valid]
        bm_lith = comp_df["Litologi"].astype(str).values[idx_nn]

    bm_df = pd.DataFrame({
        "XC": np.round(b_pts[:, 0], 2),
        "YC": np.round(b_pts[:, 1], 2),
        "ZC": np.round(b_pts[:, 2], 2),
        "XINC": float(xinc),
        "YINC": float(yinc),
        "ZINC": float(zinc),
        "Litologi": bm_lith,
    })

    prop_cols = [
        ("RQD", "RQD", 1),
        ("RMR", "RMR", 1),
        ("GSI", "GSI", 1),
        ("c_kPa", "c", 2),
        ("phi_deg", "phi", 2),
        ("density_tm3", "density", 3),
        ("E_GPa", "E", 3),
        ("UCS", "UCS", 2),
    ]
    for _, out_col, _ in prop_cols:
        bm_df[out_col] = 0.0

    # Interpolasi terdomain (hanya menggunakan data bor di dalam rumah litologi yang sama!)
    for lith, blk_idx in bm_df.groupby("Litologi").groups.items():
        sub_src = comp_df[comp_df["Litologi"].astype(str) == str(lith)]
        if len(sub_src) == 0:
            sub_src = comp_df
        src_norm = (sub_src[["X", "Y", "Z"]].values - origin) / scale
        dst_norm = b_norm[list(blk_idx)]

        if "Kriging" in interp_method:
            for src_col, out_col, dec in prop_cols:
                vals = _ordinary_kriging_3d_local(src_norm, sub_src[src_col].values.astype(float), dst_norm, k_nbr=8)
                bm_df.loc[list(blk_idx), out_col] = np.round(vals, dec)
        else:
            tree_dom = cKDTree(src_norm)
            k = min(8, len(src_norm))
            dists, idxs = tree_dom.query(dst_norm, k=k)
            if k == 1:
                for src_col, out_col, dec in prop_cols:
                    bm_df.loc[list(blk_idx), out_col] = np.round(sub_src[src_col].values[idxs], dec)
            else:
                w = 1.0 / np.maximum(dists, 1e-4) ** 2
                w_sum = np.sum(w, axis=1)
                for src_col, out_col, dec in prop_cols:
                    vals = np.sum(w * sub_src[src_col].values.astype(float)[idxs], axis=1) / w_sum
                    bm_df.loc[list(blk_idx), out_col] = np.round(vals, dec)

    bm_df["RMR_Class"] = [_rmr_class_label(v) for v in bm_df["RMR"].values]
    return bm_df


def _extract_category_solids_from_bm(bm_df: pd.DataFrame, cat_series: pd.Series) -> dict:
    """
    Helper bersama untuk membangun 3D Solid tertutup dari kolom/kategori Block Model menggunakan Marching Cubes.
    """
    if len(bm_df) == 0:
        return {}

    xs = np.sort(bm_df["XC"].unique())
    ys = np.sort(bm_df["YC"].unique())
    zs = np.sort(bm_df["ZC"].unique())
    if len(xs) < 2 or len(ys) < 2 or len(zs) < 2:
        return {}

    dx = float(bm_df["XINC"].iloc[0])
    dy = float(bm_df["YINC"].iloc[0])
    dz = float(bm_df["ZINC"].iloc[0])
    voxel_vol = dx * dy * dz

    x_idx = {v: i for i, v in enumerate(xs)}
    y_idx = {v: i for i, v in enumerate(ys)}
    z_idx = {v: i for i, v in enumerate(zs)}

    cats = cat_series.astype(str).values
    unique_cats = list(dict.fromkeys(cats))
    out_solids = {}

    for cat_name in unique_cats:
        mask = cats == cat_name
        if int(np.sum(mask)) < 6:
            continue
        vol_grid = np.full((len(xs), len(ys), len(zs)), -1.0, dtype=float)
        for xv, yv, zv in zip(bm_df["XC"].values[mask], bm_df["YC"].values[mask], bm_df["ZC"].values[mask]):
            ix, iy, iz = x_idx.get(xv), y_idx.get(yv), z_idx.get(zv)
            if ix is not None and iy is not None and iz is not None:
                vol_grid[ix, iy, iz] = 1.0

        padded = np.pad(vol_grid, pad_width=1, mode="constant", constant_values=-1.0)
        if padded.max() <= 0.0:
            continue
        try:
            verts_idx, faces, _, _ = marching_cubes(padded, level=0.0)
            verts_world = np.zeros_like(verts_idx)
            verts_world[:, 0] = (xs[0] - dx) + verts_idx[:, 0] * dx
            verts_world[:, 1] = (ys[0] - dy) + verts_idx[:, 1] * dy
            verts_world[:, 2] = (zs[0] - dz) + verts_idx[:, 2] * dz

            out_solids[cat_name] = {
                "verts": verts_world,
                "faces": faces,
                "volume_m3": round(float(np.sum(mask) * voxel_vol), 1),
                "n_triangles": int(len(faces)),
            }
        except Exception:
            continue

    return out_solids


def build_rmr_class_solids_3d(bm_df: pd.DataFrame) -> dict:
    """
    Membangun 3D Solid tertutup per Kelas Batuan RMR (Class I s/d Class V)
    langsung dari hasil estimasi Block Model Geoteknik 3D.
    """
    if len(bm_df) == 0 or "RMR_Class" not in bm_df.columns:
        return {}
    return _extract_category_solids_from_bm(bm_df, bm_df["RMR_Class"])


def build_property_shell_solids_3d(bm_df: pd.DataFrame, prop_name: str) -> dict:
    """
    Membangun 3D Solid (Iso-Shells) berdasarkan properti geoteknik pilihan:
    RMR_Class, RMR, RQD, GSI, c, phi, UCS, atau E.
    """
    if len(bm_df) == 0 or prop_name not in bm_df.columns:
        return {}
    if prop_name == "RMR_Class":
        return build_rmr_class_solids_3d(bm_df)

    vals = pd.to_numeric(bm_df[prop_name], errors="coerce").fillna(0.0).values
    if prop_name == "RMR":
        bins = [-1.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 101.0]
        names = [
            "RMR 0–20", "RMR 20–30", "RMR 30–40", "RMR 40–50",
            "RMR 50–60", "RMR 60–70", "RMR 70–80", "RMR 80–90", "RMR 90–100",
        ]
        labels = pd.cut(vals, bins=bins, labels=names, include_lowest=True).astype(str)
    elif prop_name == "RQD":
        bins = [-1.0, 25.0, 50.0, 75.0, 90.0, 101.0]
        names = ["RQD Very Poor (<25%)", "RQD Poor (25–50%)", "RQD Fair (50–75%)", "RQD Good (75–90%)", "RQD Excellent (>=90%)"]
        labels = pd.cut(vals, bins=bins, labels=names, include_lowest=True).astype(str)
    elif prop_name == "GSI":
        bins = [-1.0, 25.0, 45.0, 65.0, 80.0, 101.0]
        names = ["GSI Very Poor (<25)", "GSI Poor (25–45)", "GSI Fair (45–65)", "GSI Good (65–80)", "GSI Very Good (>=80)"]
        labels = pd.cut(vals, bins=bins, labels=names, include_lowest=True).astype(str)
    else:
        units = {"c": "kPa", "phi": "°", "UCS": "MPa", "E": "GPa"}
        u_str = units.get(prop_name, "")
        vmin, vmax = float(np.min(vals)), float(np.max(vals))
        if vmax - vmin < 1e-6:
            labels = pd.Series([f"{prop_name}: {vmin:.2f} {u_str}"] * len(vals))
        else:
            edges = np.linspace(vmin, vmax, 5)
            names = [
                f"Zone 1 Low ({edges[0]:.1f}–{edges[1]:.1f} {u_str})",
                f"Zone 2 Mod ({edges[1]:.1f}–{edges[2]:.1f} {u_str})",
                f"Zone 3 High ({edges[2]:.1f}–{edges[3]:.1f} {u_str})",
                f"Zone 4 V.High ({edges[3]:.1f}–{edges[4]:.1f} {u_str})",
            ]
            labels = pd.cut(vals, bins=[edges[0] - 1e-6, edges[1], edges[2], edges[3], edges[4] + 1e-6], labels=names, include_lowest=True).astype(str)

    return _extract_category_solids_from_bm(bm_df, pd.Series(labels))


def export_meshes_obj(solids: dict) -> str:
    lines = ["# Trilaksana Geotech Model Builder 3D - OBJ Export"]
    v_offset = 1
    for lith, m in solids.items():
        lines.append(f"o {lith}")
        verts, faces = m["verts"], m["faces"]
        for v in verts:
            lines.append(f"v {v[0]:.3f} {v[1]:.3f} {v[2]:.3f}")
        for f in faces:
            lines.append(f"f {int(f[0])+v_offset} {int(f[1])+v_offset} {int(f[2])+v_offset}")
        v_offset += len(verts)
    return "\n".join(lines)


def export_meshes_stl(solids: dict) -> str:
    lines = ["solid Trilaksana_Geotech_3D"]
    for lith, m in solids.items():
        verts, faces = m["verts"], m["faces"]
        for f in faces:
            v0, v1, v2 = verts[int(f[0])], verts[int(f[1])], verts[int(f[2])]
            n = np.cross(v1 - v0, v2 - v0)
            norm = np.linalg.norm(n)
            if norm > 1e-9:
                n = n / norm
            else:
                n = np.array([0.0, 0.0, 1.0])
            lines.append(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
            lines.append("    outer loop")
            lines.append(f"      vertex {v0[0]:.3f} {v0[1]:.3f} {v0[2]:.3f}")
            lines.append(f"      vertex {v1[0]:.3f} {v1[1]:.3f} {v1[2]:.3f}")
            lines.append(f"      vertex {v2[0]:.3f} {v2[1]:.3f} {v2[2]:.3f}")
            lines.append("    endloop")
            lines.append("  endfacet")
    lines.append("endsolid Trilaksana_Geotech_3D")
    return "\n".join(lines)


def export_meshes_dxf(solids: dict) -> str:
    """Ekspor 3DFACE DXF kompatibel dengan Software CAD & Pertambangan 3D."""
    import re
    lines = ["0", "SECTION", "2", "ENTITIES"]
    color_map = {
        "WASTE": 8, "ORE": 1, "BZ": 3, "TOPSOIL": 32, "SOIL/CLAY": 42,
        "ANDESIT LAPUK": 2, "ANDESIT SEGAR": 5, "KUARSA": 6,
        "CLASS I (VERY GOOD ROCK)": 3, "CLASS II (GOOD ROCK)": 5,
        "CLASS III (FAIR ROCK)": 2, "CLASS IV (POOR ROCK)": 30, "CLASS V (VERY POOR ROCK)": 1,
    }
    fallback_cols = [1, 2, 3, 4, 5, 6, 30, 42]
    for idx_l, (lith, m) in enumerate(solids.items()):
        layer = re.sub(r"[^A-Za-z0-9_]+", "_", str(lith)).strip("_") or f"LAYER_{idx_l+1}"
        col_id = color_map.get(str(lith).upper(), fallback_cols[idx_l % len(fallback_cols)])
        verts, faces = m["verts"], m["faces"]
        for f in faces:
            v0, v1, v2 = verts[int(f[0])], verts[int(f[1])], verts[int(f[2])]
            lines.extend([
                "0", "3DFACE",
                "8", layer,
                "62", str(col_id),
                "10", f"{v0[0]:.3f}", "20", f"{v0[1]:.3f}", "30", f"{v0[2]:.3f}",
                "11", f"{v1[0]:.3f}", "21", f"{v1[1]:.3f}", "31", f"{v1[2]:.3f}",
                "12", f"{v2[0]:.3f}", "22", f"{v2[1]:.3f}", "32", f"{v2[2]:.3f}",
                "13", f"{v2[0]:.3f}", "23", f"{v2[1]:.3f}", "33", f"{v2[2]:.3f}",
            ])
    lines.extend(["0", "ENDSEC", "0", "EOF"])
    return "\n".join(lines)


def export_meshes_dxf_zip(solids: dict) -> bytes:
    """Ekspor file .zip berisi satu file .dxf terpisah untuk setiap layer/kelas solid."""
    import io
    import re
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx_l, (name, mesh) in enumerate(solids.items()):
            safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_") or f"Layer_{idx_l+1}"
            dxf_str = export_meshes_dxf({name: mesh})
            zf.writestr(f"{safe_name}.dxf", dxf_str.encode("utf-8"))
    return buf.getvalue()


def generate_geotech_report_html(
    n_holes: int, df_int: pd.DataFrame, solids: dict, bm_df: pd.DataFrame, model_method: str, interp_method: str
) -> str:
    now_str = datetime.now().strftime("%d %B %Y %H:%M WIB")
    summary = (
        df_int.groupby("Litologi")
        .agg(
            Interval=("BHID", "count"),
            RQD_Avg=("RQD", "mean"),
            RMR_Avg=("RMR", "mean"),
            GSI_Avg=("GSI", "mean"),
            UCS_Avg=("UCS", "mean"),
            c_Avg=("c_kPa", "mean"),
            phi_Avg=("phi_deg", "mean"),
            E_Avg=("E_GPa", "mean"),
        )
        .reset_index()
    )
    rows_html = ""
    for _, r in summary.iterrows():
        lith = str(r["Litologi"])
        vol = solids.get(lith, {}).get("volume_m3", 0.0)
        rows_html += (
            f"<tr><td><b>{lith}</b></td><td>{int(r['Interval'])}</td>"
            f"<td>{r['RQD_Avg']:.1f}%</td><td>{r['RMR_Avg']:.1f}</td><td>{r['GSI_Avg']:.1f}</td>"
            f"<td>{r['UCS_Avg']:.1f} MPa</td><td>{r['c_Avg']:.1f} kPa</td><td>{r['phi_Avg']:.1f}&deg;</td>"
            f"<td>{r['E_Avg']:.2f} GPa</td><td>{vol:,.0f} m&sup3;</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<title>Laporan Pemodelan Geoteknik 3D - Trilaksana Mining Suite</title>
<style>
  body {{ font-family: Arial, sans-serif; color: #0f172a; margin: 28px; line-height: 1.5; }}
  h1 {{ color: #001871; border-bottom: 3px solid #0870d3; padding-bottom: 6px; }}
  .meta {{ background: #f1f5f9; padding: 12px 16px; border-radius: 8px; margin-bottom: 18px; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 12.5px; }}
  th {{ background: #001871; color: #fff; padding: 8px; text-align: left; }}
  td {{ border-bottom: 1px solid #cbd5e1; padding: 7px 8px; }}
  .footer {{ margin-top: 28px; font-size: 11.5px; color: #475569; border-top: 1px solid #cbd5e1; padding-top: 8px; }}
</style>
</head>
<body>
  <h1>Laporan Teknis Pemodelan Geoteknik 3D (Modul 20)</h1>
  <div class="meta">
    <b>Tanggal Cetak:</b> {now_str} &nbsp;|&nbsp;
    <b>Jumlah Lubang Bor:</b> {n_holes} titik &nbsp;|&nbsp;
    <b>Total Interval:</b> {len(df_int)} &nbsp;|&nbsp;
    <b>Total Blok 3D:</b> {len(bm_df):,}<br/>
    <b>Metode Solid 3D:</b> {model_method} &nbsp;|&nbsp;
    <b>Interpolasi Properti:</b> {interp_method}
  </div>
  <h3>Ringkasan Statistik RQD, RMR (Bieniawski 1989), GSI, Properti Batuan & Volume Solid 3D</h3>
  <table>
    <thead>
      <tr>
        <th>Litologi</th><th>Interval</th><th>RQD</th><th>RMR89</th><th>GSI</th>
        <th>UCS</th><th>Kohesi (c)</th><th>Sudut Geser (&phi;)</th><th>Modulus (E)</th><th>Volume Solid 3D</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
  <div class="footer">
    Trilaksana Geotech Model Builder 3D &mdash; Lead Architect: Dr. Ir. Ahmad Raymond Trilaksana, S.T., M.Ak., IPM, ASEAN Eng. (ahmad.raymond@trilaksanamining.my.id)
  </div>
</body>
</html>"""
