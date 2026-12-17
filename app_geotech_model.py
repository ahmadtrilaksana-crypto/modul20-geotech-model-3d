"""
=============================================================================
MODUL 20: TRILAKSANA 3D GEOTECH MODEL BUILDER
Trilaksana Mining Suite - Tahap 1
Lead Architect: Dr. Ir. Ahmad Raymond Trilaksana, S.T., M.Ak., IPM, ASEAN Eng.
=============================================================================
"""

import importlib
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import geotech_engine
importlib.reload(geotech_engine)
from geotech_sample_builder import (
    prepare_125_sample_dataset,
    generate_layered_200_drillholes,
)
from geotech_engine import (
    DEFAULT_LITHOLOGY_PROPERTIES,
    standardize_geotech_table,
    desurvey_drillholes,
    compute_interval_geotech_properties,
    composite_geotech_intervals,
    build_lithology_solids_3d,
    build_geotech_block_model_3d,
    build_rmr_class_solids_3d,
    build_property_shell_solids_3d,
    export_meshes_obj,
    export_meshes_stl,
    export_meshes_dxf,
    export_meshes_dxf_zip,
    generate_geotech_report_html,
)
from project_io_m20 import serialize_m20art, deserialize_m20art

st.set_page_config(
    page_title="Modul 20: Geotech Model Builder 3D - Trilaksana Mining Suite",
    page_icon="🪨",
    layout="wide",
    initial_sidebar_state="expanded",
)

import core.cloud_auth
import core.auth_portal
importlib.reload(core.cloud_auth)
importlib.reload(core.auth_portal)
from core.auth_portal import check_authentication, render_auth_sidebar
check_authentication("Modul 20: Trilaksana 3D Geotech Model Builder")
render_auth_sidebar()

if "lith_props_df" not in st.session_state:
    st.session_state["lith_props_df"] = DEFAULT_LITHOLOGY_PROPERTIES.copy()

with st.sidebar.expander("💾 Simpan / Buka Project (.m20art)", expanded=False):
    m20_proj_name = st.text_input("Nama Project:", value=st.session_state.get("m20_proj_name", "GeotechModel3D_M20"), key="m20_proj_name")
    up_m20art = st.file_uploader("📂 Open Project (.m20art)", type=["m20art"], key="m20art_uploader")
    if up_m20art is not None:
        up_sig = f"{up_m20art.name}:{up_m20art.size}"
        if st.session_state.get("m20art_loaded_sig") != up_sig:
            try:
                loaded = deserialize_m20art(up_m20art.getvalue())
                man = loaded["manifest"]
                sb = man.get("sidebar", {})
                if loaded.get("lith_props_df") is not None:
                    st.session_state["lith_props_df"] = loaded["lith_props_df"]
                if loaded.get("uploaded_drillholes") is not None:
                    st.session_state["m20_uploaded_drillholes"] = loaded["uploaded_drillholes"]
                else:
                    st.session_state.pop("m20_uploaded_drillholes", None)
                for wk, wv in sb.items():
                    if wv is not None:
                        st.session_state[wk] = wv
                st.session_state["m20art_loaded_sig"] = up_sig
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal membuka .m20art: {exc}")

    _m20_sb = {
        k: st.session_state.get(k)
        for k in [
            "m20_data_mode", "m20_solid_method", "m20_grid_res", "m20_comp_len",
            "m20_interp_method", "m20_xinc", "m20_yinc", "m20_zinc",
        ]
        if k in st.session_state
    }
    _m20_bytes = serialize_m20art(
        project_name=m20_proj_name,
        data_mode=str(st.session_state.get("m20_data_mode", "125 Titik Bor Asli + Geotech Log")),
        sidebar_state=_m20_sb,
        lith_props_df=st.session_state["lith_props_df"],
        uploaded_drillholes=st.session_state.get("m20_uploaded_drillholes")
        if str(st.session_state.get("m20_data_mode", "")).startswith("Upload")
        else None,
    )
    _safe_m20 = "".join(c if c.isalnum() or c in "-_" else "_" for c in m20_proj_name.strip()) or "GeotechModel3D_M20"
    st.download_button(
        "💾 Save Project (.m20art)",
        data=_m20_bytes,
        file_name=f"{_safe_m20}.m20art",
        mime="application/octet-stream",
        use_container_width=True,
    )

st.markdown(
    """
    <style>
      .stApp { background-color: #0b1120; color: #e2e8f0; }
      .hero-box {
        background: linear-gradient(135deg, #001871 0%, #0870d3 100%);
        padding: 16px 22px; border-radius: 12px; margin-bottom: 14px;
        border: 1px solid rgba(56, 189, 248, 0.35);
      }
      .hero-title { font-size: 1.45rem; font-weight: 800; color: #ffffff; margin: 0; }
      .hero-sub { font-size: 0.88rem; color: #cbd5e1; margin-top: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
      <div class="hero-title">🪨 Modul 20: Geotech Model Builder 3D</div>
      <div class="hero-sub">
        Implicit Surface Modeling (RBF + Marching Cubes) • RQD, RMR (Bieniawski 1989), GSI, Hoek-Brown &amp; Mohr-Coulomb •
        Domained 3D Block Model &amp; Ekspor CAD/GIS Universal (.csv, .obj, .stl, .dxf)
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_125_DIR = os.path.join(BASE_DIR, "Sample_Data_125")

# =============================================================================
# SIDEBAR: SUMBER DATA & PARAMETER PEMODELAN 3D
# =============================================================================
st.sidebar.header("📂 1. Sumber Data Bor Geoteknik")
data_mode = st.sidebar.radio(
    "Pilih Dataset Bor:",
    [
        "125 Titik Bor Asli + Geotech Log",
        "200 Titik Bor Berlapis (Topsoil–Andesit–Kuarsa)",
        "Upload File CSV Sendiri",
    ],
    key="m20_data_mode",
)

if data_mode.startswith("125"):
    raw_data = prepare_125_sample_dataset(SAMPLE_125_DIR)
elif data_mode.startswith("200"):
    raw_data = generate_layered_200_drillholes(seed=101)
else:
    up_c = st.sidebar.file_uploader("Upload COLLAR (CSV/Excel)", type=["csv", "xlsx", "xls"])
    up_s = st.sidebar.file_uploader("Upload SURVEY (CSV/Excel)", type=["csv", "xlsx", "xls"])
    up_l = st.sidebar.file_uploader("Upload LITOLOGI (CSV/Excel)", type=["csv", "xlsx", "xls"])
    up_g = st.sidebar.file_uploader("Upload GEOTECH_LOG (CSV/Excel, Opsional)", type=["csv", "xlsx", "xls"])

    def _read_up(uf, ttype):
        if uf.name.lower().endswith((".xlsx", ".xls")):
            df_raw = pd.read_excel(uf)
        else:
            df_raw = pd.read_csv(uf, sep=None, engine="python")
        return standardize_geotech_table(df_raw, ttype)

    saved_dh = st.session_state.get("m20_uploaded_drillholes")
    if up_c and up_s and up_l:
        raw_data = {
            "collar": _read_up(up_c, "collar"),
            "survey": _read_up(up_s, "survey"),
            "lithology": _read_up(up_l, "lithology"),
            "geotech": _read_up(up_g, "geotech") if up_g else None,
        }
        st.session_state["m20_uploaded_drillholes"] = raw_data
    elif saved_dh is not None:
        raw_data = saved_dh
        st.sidebar.info("📂 Data bor dipulihkan dari file project `.m20art`.")
    else:
        st.sidebar.warning("Menunggu unggahan file CSV di atas.")
        st.info(
            "📂 **Mode Upload File CSV Sendiri Aktif.** Silakan unggah **`COLLAR.csv`**, **`SURVEY.csv`**, **`LITOLOGI.csv`**, dan **`GEOTECH_LOG.csv`** pada panel sebelah kiri untuk membangun model 3D Anda."
        )
        tmpl_125 = prepare_125_sample_dataset(SAMPLE_125_DIR)
        st.markdown("**Belum punya formatnya? Unduh template contoh CSV di bawah ini:**")
        td1, td2, td3, td4 = st.columns(4)
        td1.download_button("📥 Template COLLAR.csv", data=tmpl_125["collar"].head(10).to_csv(index=False).encode("utf-8"), file_name="Template_COLLAR.csv", mime="text/csv", use_container_width=True)
        td2.download_button("📥 Template SURVEY.csv", data=tmpl_125["survey"].head(10).to_csv(index=False).encode("utf-8"), file_name="Template_SURVEY.csv", mime="text/csv", use_container_width=True)
        td3.download_button("📥 Template LITOLOGI.csv", data=tmpl_125["lithology"].head(10).to_csv(index=False).encode("utf-8"), file_name="Template_LITOLOGI.csv", mime="text/csv", use_container_width=True)
        td4.download_button("📥 Template GEOTECH_LOG.csv", data=tmpl_125["geotech"].head(15).to_csv(index=False).encode("utf-8"), file_name="Template_GEOTECH_LOG.csv", mime="text/csv", use_container_width=True)
        st.stop()

collar_df = raw_data["collar"]
survey_df = raw_data["survey"]
litho_df = raw_data["lithology"]
geotech_df = raw_data["geotech"]

st.sidebar.header("🧊 2. Parameter Solid & Block Model")
solid_method = st.sidebar.selectbox(
    "Metode Wireframe / Solid 3D:",
    ["Implicit RBF + Marching Cubes", "Indicator IDW (Discrete)"],
    key="m20_solid_method",
)
grid_res = st.sidebar.slider("Resolusi Grid Solid 3D:", min_value=18, max_value=36, value=24, step=2, key="m20_grid_res")
comp_len = st.sidebar.slider("Panjang Komposit Bor (m):", min_value=1.0, max_value=5.0, value=2.0, step=0.5, key="m20_comp_len")

interp_method = st.sidebar.selectbox(
    "Interpolasi Properti (Domained):",
    ["Domained IDW 3D", "Domained Ordinary Kriging 3D"],
    key="m20_interp_method",
)

# Otomatis sesuaikan ukuran blok default berdasarkan rentang koordinat data
x_span = float(collar_df["X"].max() - collar_df["X"].min())
y_span = float(collar_df["Y"].max() - collar_df["Y"].min())
default_xy = max(10.0, round(max(x_span, y_span) / 36.0, 0))
c_blk1, c_blk2, c_blk3 = st.sidebar.columns(3)
xinc = c_blk1.number_input("XINC (m)", min_value=5.0, max_value=100.0, value=float(default_xy), step=5.0, key="m20_xinc")
yinc = c_blk2.number_input("YINC (m)", min_value=5.0, max_value=100.0, value=float(default_xy), step=5.0, key="m20_yinc")
zinc = c_blk3.number_input("ZINC (m)", min_value=1.0, max_value=20.0, value=4.0, step=1.0, key="m20_zinc")

if "lith_props_df" not in st.session_state:
    st.session_state["lith_props_df"] = DEFAULT_LITHOLOGY_PROPERTIES.copy()


# =============================================================================
# PIPELINE PERHITUNGAN GEOTEKNIK & PEMODELAN 3D (CACHED)
# =============================================================================
@st.cache_data(show_spinner=False)
def _run_geotech_pipeline(c_df, s_df, l_df, g_df, props_df, s_method, g_res, c_len, i_method, dx, dy, dz, cache_ver=4):
    ds_df = desurvey_drillholes(c_df, s_df, l_df, g_df)
    int_df = compute_interval_geotech_properties(ds_df, props_df)
    comp_df = composite_geotech_intervals(int_df, comp_len=c_len)
    solids = build_lithology_solids_3d(int_df, method=s_method, grid_res=g_res)
    bm_df = build_geotech_block_model_3d(comp_df, xinc=dx, yinc=dy, zinc=dz, interp_method=i_method, solids=solids)
    rmr_solids = build_rmr_class_solids_3d(bm_df)
    return int_df, comp_df, solids, bm_df, rmr_solids


with st.spinner("Membangun Wireframe/Solid 3D & Block Model Geoteknik..."):
    int_df, comp_df, solids, bm_df, rmr_solids = _run_geotech_pipeline(
        collar_df,
        survey_df,
        litho_df,
        geotech_df,
        st.session_state["lith_props_df"],
        solid_method,
        grid_res,
        comp_len,
        interp_method,
        xinc,
        yinc,
        zinc,
        cache_ver=4,
    )

# KPI RINGKAS DI ATAS
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Jumlah Lubang Bor", f"{len(collar_df):,} titik")
k2.metric("Domain Solid 3D", f"{len(solids)} litologi")
k3.metric("Rata-rata RQD", f"{int_df['RQD'].mean():.1f}%")
k4.metric("Rata-rata RMR89", f"{int_df['RMR'].mean():.1f}")
k5.metric("Total Blok 3D", f"{len(bm_df):,} blok")

LITH_COLORS = {
    "WASTE": "#64748b",
    "ORE": "#f59e0b",
    "BZ": "#38bdf8",
    "Topsoil": "#a16207",
    "Soil/Clay": "#ea580c",
    "Andesit Lapuk": "#eab308",
    "Andesit Segar": "#0284c7",
    "Kuarsa": "#a855f7",
}

RMR_CLASS_COLORS = {
    "Class I (Very Good Rock)": "#10b981",
    "Class II (Good Rock)": "#38bdf8",
    "Class III (Fair Rock)": "#facc15",
    "Class IV (Poor Rock)": "#f97316",
    "Class V (Very Poor Rock)": "#ef4444",
}

tabs = st.tabs([
    "🧊 1. 3D Solid, Wireframe & Block Model",
    "📐 2. Cross-Section 2D Otomatis",
    "🪨 3. RQD, RMR89 & Material Properties",
    "💾 4. Ekspor (CSV/OBJ/STL/DXF) & Laporan",
    "📖 5. Panduan Format CSV & Kamus Kolom",
])

# -----------------------------------------------------------------------------
# TAB 1: VISUALISASI 3D INTERAKTIF
# -----------------------------------------------------------------------------
with tabs[0]:
    opt1, opt2, opt3, opt4, opt5 = st.columns(5)
    show_holes = opt1.checkbox("Tampilkan Titik Bor", value=True)
    show_solids = opt2.checkbox("Tampilkan 3D Solid", value=True)
    show_wire = opt3.checkbox("Tampilkan Wireframe DTM & Kontur", value=False)
    show_blocks = opt4.checkbox("Tampilkan Block Model", value=True)
    color_prop = opt5.selectbox("Warna Block Model:", ["RMR_Class", "Litologi", "RMR", "RQD", "GSI", "c", "phi", "UCS", "E"])

    lay_col1, lay_col2, lay_col3 = st.columns([1.8, 1.1, 0.9])
    all_lith_layers = list(dict.fromkeys(list(solids.keys()) + list(bm_df["Litologi"].astype(str).unique())))
    active_layers = lay_col1.multiselect(
        "Filter Layer Litologi / Batuan Aktif:",
        options=all_lith_layers,
        default=all_lith_layers,
    )
    solid_type_mode = lay_col2.selectbox(
        "Tipe 3D Solid:",
        ["Litologi", "RMR_Class", "RMR", "RQD", "GSI", "c", "phi", "UCS", "E"],
    )
    z_exag = lay_col3.slider("Skala Vertikal (Z-Scale):", min_value=1.0, max_value=5.0, value=2.0, step=0.5)

    fig3d = go.Figure()

    SHELL_PALETTE = ["#ef4444", "#f97316", "#facc15", "#38bdf8", "#10b981", "#a855f7"]
    if show_solids or show_wire:
        if solid_type_mode == "Litologi":
            active_solid_dict = solids
            active_cmap = LITH_COLORS
        elif solid_type_mode == "RMR_Class":
            active_solid_dict = rmr_solids
            active_cmap = RMR_CLASS_COLORS
        else:
            active_solid_dict = build_property_shell_solids_3d(bm_df, solid_type_mode)
            active_cmap = {
                k: SHELL_PALETTE[idx_s % len(SHELL_PALETTE)]
                for idx_s, k in enumerate(sorted(active_solid_dict.keys()))
            }

        for s_name, m in active_solid_dict.items():
            if solid_type_mode == "Litologi" and s_name not in active_layers:
                continue
            verts, faces = m["verts"], m["faces"]
            col_hex = active_cmap.get(s_name, "#10b981")
            if show_solids:
                fig3d.add_trace(
                    go.Mesh3d(
                        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                        name=f"Solid: {s_name} ({m['volume_m3']:,.0f} m³)",
                        color=col_hex,
                        opacity=0.48,
                        flatshading=True,
                        showlegend=True,
                    )
                )
            if show_wire:
                dtm_x, dtm_y, dtm_z = m.get("dtm_wire", ([], [], []))
                if dtm_x:
                    fig3d.add_trace(
                        go.Scatter3d(
                            x=dtm_x, y=dtm_y, z=dtm_z, mode="lines",
                            line=dict(color=col_hex, width=2.0),
                            name=f"Wireframe DTM: {s_name}",
                        )
                    )
                cnt_x, cnt_y, cnt_z = m.get("contours", ([], [], []))
                if cnt_x:
                    fig3d.add_trace(
                        go.Scatter3d(
                            x=cnt_x, y=cnt_y, z=cnt_z, mode="lines",
                            line=dict(color="#ffffff", width=2.2),
                            name=f"Kontur Elevasi: {s_name}",
                        )
                    )

    if show_blocks and len(bm_df) > 0:
        bm_filtered = bm_df[bm_df["Litologi"].astype(str).isin(active_layers)]
        bm_vis = bm_filtered if len(bm_filtered) <= 9000 else bm_filtered.sample(9000, random_state=42)
        if color_prop in ("Litologi", "RMR_Class"):
            cmap_use = LITH_COLORS if color_prop == "Litologi" else RMR_CLASS_COLORS
            for cat_val, grp in bm_vis.groupby(color_prop):
                fig3d.add_trace(
                    go.Scatter3d(
                        x=grp["XC"], y=grp["YC"], z=grp["ZC"],
                        mode="markers",
                        marker=dict(size=5.4, symbol="square", color=cmap_use.get(str(cat_val), "#38bdf8"), opacity=0.88),
                        text=[f"{l} | {rc}<br>RMR:{r:.1f} | RQD:{q:.1f}%<br>c:{c:.1f} kPa | phi:{p:.1f}°" for l, rc, r, q, c, p in zip(grp["Litologi"], grp["RMR_Class"], grp["RMR"], grp["RQD"], grp["c"], grp["phi"])],
                        hoverinfo="text",
                        name=f"{cat_val}",
                    )
                )
        elif len(bm_vis) > 0:
            fig3d.add_trace(
                go.Scatter3d(
                    x=bm_vis["XC"], y=bm_vis["YC"], z=bm_vis["ZC"],
                    mode="markers",
                    marker=dict(
                        size=4.5,
                        symbol="square",
                        color=bm_vis[color_prop],
                        colorscale="Viridis",
                        colorbar=dict(title=color_prop),
                        opacity=0.85,
                    ),
                    text=[f"{l}<br>{color_prop}: {v:.2f}" for l, v in zip(bm_vis["Litologi"], bm_vis[color_prop])],
                    hoverinfo="text",
                    name=f"Block ({color_prop})",
                )
            )

    if show_holes:
        # 1. Garis sumbu bor utuh dari collar ke dasar lubang bor
        hx, hy, hz = [], [], []
        for bh_id, grp_bh in int_df.groupby("BHID", sort=False):
            g_sorted = grp_bh.sort_values("From")
            hx.extend(g_sorted["X"].tolist() + [None])
            hy.extend(g_sorted["Y"].tolist() + [None])
            hz.extend(g_sorted["Z"].tolist() + [None])
        if hx:
            fig3d.add_trace(
                go.Scatter3d(
                    x=hx, y=hy, z=hz,
                    mode="lines",
                    line=dict(color="rgba(226, 232, 240, 0.35)", width=1.6),
                    name="Jejak Lubang Bor 3D",
                    hoverinfo="skip",
                )
            )

        # 2. Interval batang bor utuh berwarna mengikuti Tipe 3D Solid aktif
        hole_attr = solid_type_mode
        int_col_map = {"c": "c_kPa", "phi": "phi_deg", "E": "E_GPa"}
        df_h = int_df[int_df["Litologi"].astype(str).isin(active_layers)] if hole_attr == "Litologi" else int_df
        if len(df_h) > 4500:
            df_h = df_h.iloc[:: max(1, len(df_h) // 4500)]

        if hole_attr in ("Litologi", "RMR_Class"):
            h_cmap = LITH_COLORS if hole_attr == "Litologi" else RMR_CLASS_COLORS
            for cat_h, grp_h in df_h.groupby(hole_attr):
                fig3d.add_trace(
                    go.Scatter3d(
                        x=grp_h["X"], y=grp_h["Y"], z=grp_h["Z"],
                        mode="markers",
                        marker=dict(size=3.6, color=h_cmap.get(str(cat_h), "#38bdf8"), opacity=0.95),
                        text=[
                            f"<b>{b}</b> ({f:.1f}–{t:.1f} m)<br>Litologi: {l} | {rc}<br>RMR: {r:.1f} | RQD: {q:.1f}%"
                            for b, f, t, l, rc, r, q in zip(
                                grp_h["BHID"], grp_h["From"], grp_h["To"], grp_h["Litologi"], grp_h["RMR_Class"], grp_h["RMR"], grp_h["RQD"]
                            )
                        ],
                        hoverinfo="text",
                        name=f"Bor ({hole_attr}): {cat_h}",
                    )
                )
        else:
            src_col_h = int_col_map.get(hole_attr, hole_attr)
            if src_col_h in df_h.columns:
                fig3d.add_trace(
                    go.Scatter3d(
                        x=df_h["X"], y=df_h["Y"], z=df_h["Z"],
                        mode="markers",
                        marker=dict(
                            size=3.6,
                            color=df_h[src_col_h],
                            colorscale="RdYlGn" if hole_attr in ("RMR", "RQD", "GSI") else "Viridis",
                            colorbar=dict(title=f"Bor {hole_attr}", x=1.08),
                            opacity=0.95,
                        ),
                        text=[
                            f"<b>{b}</b> ({f:.1f}–{t:.1f} m)<br>Litologi: {l}<br>{hole_attr}: {v:.2f}"
                            for b, f, t, l, v in zip(df_h["BHID"], df_h["From"], df_h["To"], df_h["Litologi"], df_h[src_col_h])
                        ],
                        hoverinfo="text",
                        name=f"Bor ({hole_attr})",
                    )
                )

        # 3. Titik Collar di permukaan
        fig3d.add_trace(
            go.Scatter3d(
                x=collar_df["X"], y=collar_df["Y"], z=collar_df["Z"],
                mode="markers",
                marker=dict(size=3.5, color="#ffffff"),
                text=collar_df["BHID"],
                name="Collar Bor",
            )
        )

    dx_s = max(1.0, float(collar_df["X"].max() - collar_df["X"].min()))
    dy_s = max(1.0, float(collar_df["Y"].max() - collar_df["Y"].min()))
    dz_s = max(1.0, float(int_df["Z"].max() - int_df["Z"].min()))
    fig3d.update_layout(
        template="plotly_dark",
        height=620,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(
            xaxis_title="East (X)",
            yaxis_title="North (Y)",
            zaxis_title="Elevasi (Z)",
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=round(dy_s / dx_s, 3), z=round((dz_s / dx_s) * z_exag, 3)),
        ),
    )
    st.plotly_chart(fig3d, use_container_width=True)

    # Ringkasan Volume Solid 3D
    if solids:
        vol_rows = [
            {"Domain Litologi": k, "Volume Solid 3D (m³)": f"{v['volume_m3']:,.1f}", "Jumlah Segitiga Mesh": f"{v['n_triangles']:,}"}
            for k, v in solids.items()
        ]
        st.dataframe(pd.DataFrame(vol_rows), use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# TAB 2: CROSS-SECTION 2D OTOMATIS
# -----------------------------------------------------------------------------
with tabs[1]:
    cs_c1, cs_c2, cs_c3 = st.columns(3)
    axis_dir = cs_c1.radio("Arah Sayatan:", ["West–East (Slice Northing Y)", "South–North (Slice Easting X)"], horizontal=True)
    slice_prop = cs_c2.selectbox("Warna Blok Penampang:", ["RMR_Class", "Litologi", "RMR", "RQD", "GSI", "c", "phi"])
    if axis_dir.startswith("West"):
        y_vals = sorted(bm_df["YC"].unique())
        sel_coord = cs_c3.select_slider("Koordinat Northing (Y):", options=y_vals, value=y_vals[len(y_vals) // 2])
        sec_bm = bm_df[np.abs(bm_df["YC"] - sel_coord) <= yinc * 0.6]
        sec_bh = int_df[np.abs(int_df["Y"] - sel_coord) <= yinc * 0.8]
        x_col_bm, x_col_bh, x_lbl = "XC", "X", "Easting (X)"
    else:
        x_vals = sorted(bm_df["XC"].unique())
        sel_coord = cs_c3.select_slider("Koordinat Easting (X):", options=x_vals, value=x_vals[len(x_vals) // 2])
        sec_bm = bm_df[np.abs(bm_df["XC"] - sel_coord) <= xinc * 0.6]
        sec_bh = int_df[np.abs(int_df["X"] - sel_coord) <= xinc * 0.8]
        x_col_bm, x_col_bh, x_lbl = "YC", "Y", "Northing (Y)"

    if slice_prop in ("Litologi", "RMR_Class"):
        fig_sec = px.scatter(
            sec_bm, x=x_col_bm, y="ZC", color=slice_prop,
            color_discrete_map=LITH_COLORS if slice_prop == "Litologi" else RMR_CLASS_COLORS,
            hover_data=["Litologi", "RMR_Class", "RQD", "RMR", "GSI", "c", "phi"],
            template="plotly_dark", height=480,
            title=f"Penampang Geoteknik 2D ({slice_prop}) — {axis_dir} = {sel_coord:,.1f}",
        )
    else:
        fig_sec = px.scatter(
            sec_bm, x=x_col_bm, y="ZC", color=slice_prop,
            color_continuous_scale="RdYlGn" if slice_prop in ("RMR", "RQD", "GSI") else "Viridis",
            hover_data=["Litologi", "RQD", "RMR", "c", "phi"],
            template="plotly_dark", height=480,
            title=f"Penampang Geoteknik 2D ({slice_prop}) — {axis_dir} = {sel_coord:,.1f}",
        )
    fig_sec.update_traces(marker=dict(size=14, symbol="square"))
    if len(sec_bh) > 0:
        fig_sec.add_trace(
            go.Scatter(
                x=sec_bh[x_col_bh], y=sec_bh["Z"], mode="markers",
                marker=dict(size=5, color="#ffffff", line=dict(width=1, color="#0f172a")),
                text=[f"{b} | {l} | RMR:{r:.1f}" for b, l, r in zip(sec_bh["BHID"], sec_bh["Litologi"], sec_bh["RMR"])],
                name="Interval Bor Terdekat",
            )
        )
    fig_sec.update_layout(xaxis_title=x_lbl, yaxis_title="Elevasi (Z)")
    st.plotly_chart(fig_sec, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 3: RQD, RMR (BIENIAWSKI 1989) & MATERIAL PROPERTIES
# -----------------------------------------------------------------------------
with tabs[2]:
    st.markdown("#### ⚙️ Tabel Properti Material Default per Litologi (Dapat Diedit)")
    edited_props = st.data_editor(st.session_state["lith_props_df"], use_container_width=True, hide_index=True, num_rows="dynamic")
    if st.button("🔄 Terapkan Perubahan Properti & Hitung Ulang", type="primary"):
        st.session_state["lith_props_df"] = edited_props.copy()
        st.rerun()

    st.markdown("---")
    c_t1, c_t2 = st.columns([1.0, 1.4])
    with c_t1:
        cls_counts = int_df["RMR_Class"].value_counts().reset_index()
        cls_counts.columns = ["Kelas RMR (Bieniawski 1989)", "Jumlah Interval"]
        fig_rmr = px.bar(
            cls_counts, x="Jumlah Interval", y="Kelas RMR (Bieniawski 1989)", orientation="h",
            color="Kelas RMR (Bieniawski 1989)", template="plotly_dark", height=340,
            title="Distribusi Kelas Massa Batuan (RMR89)",
        )
        fig_rmr.update_layout(showlegend=False)
        st.plotly_chart(fig_rmr, use_container_width=True)
    with c_t2:
        st.markdown("**📋 Sampel Log Geoteknik Terhitung (Interval Bor):**")
        st.dataframe(
            int_df[["BHID", "From", "To", "Litologi", "RQD", "UCS", "RMR", "GSI", "c_kPa", "phi_deg", "E_GPa", "RMR_Class"]].head(200),
            use_container_width=True, hide_index=True, height=310,
        )

# -----------------------------------------------------------------------------
# TAB 4: EKSPOR DATA (CSV, OBJ, STL, DXF) & LAPORAN
# -----------------------------------------------------------------------------
with tabs[3]:
    st.subheader("💾 Ekspor Block Model 3D, Wireframe/Solid & Laporan Teknis")
    solid_opts = ["Litologi", "RMR_Class", "RMR", "RQD", "GSI", "c", "phi", "UCS", "E"]
    default_exp_idx = solid_opts.index(solid_type_mode) if solid_type_mode in solid_opts else 0
    export_solid_type = st.radio(
        "Pilih Tipe 3D Solid yang Ingin Diekspor (.obj / .stl / .dxf):",
        options=solid_opts,
        index=default_exp_idx,
        horizontal=True,
        key="export_solid_type_radio",
    )
    if export_solid_type == "Litologi":
        export_solids_dict = solids
    elif export_solid_type == "RMR_Class":
        export_solids_dict = rmr_solids
    else:
        export_solids_dict = build_property_shell_solids_3d(bm_df, export_solid_type)

    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "📥 Unduh Geotech Block Model 3D (.csv)",
            data=bm_df.to_csv(index=False).encode("utf-8"),
            file_name="Geotech_Block_Model_3D.csv",
            mime="text/csv",
            use_container_width=True,
            type="primary",
        )
        st.download_button(
            "📥 Unduh Data Interval RQD & RMR (.csv)",
            data=int_df.to_csv(index=False).encode("utf-8"),
            file_name="Geotech_Drillhole_RMR_Intervals.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with e2:
        st.download_button(
            f"🧊 Unduh 3D Solid {export_solid_type} (.obj)",
            data=export_meshes_obj(export_solids_dict).encode("utf-8"),
            file_name=f"Geotech_Solids_{export_solid_type}.obj",
            mime="text/plain",
            use_container_width=True,
        )
        st.download_button(
            f"🧊 Unduh 3D Solid {export_solid_type} (.stl)",
            data=export_meshes_stl(export_solids_dict).encode("utf-8"),
            file_name=f"Geotech_Solids_{export_solid_type}.stl",
            mime="text/plain",
            use_container_width=True,
        )
    with e3:
        st.download_button(
            f"📐 Unduh 3D Solid {export_solid_type} Gabungan (.dxf)",
            data=export_meshes_dxf(export_solids_dict).encode("utf-8"),
            file_name=f"Geotech_Solids_{export_solid_type}.dxf",
            mime="application/dxf",
            use_container_width=True,
        )
        st.download_button(
            f"📦 Unduh ZIP DXF Terpecah per Layer {export_solid_type} (.zip)",
            data=export_meshes_dxf_zip(export_solids_dict),
            file_name=f"Geotech_Solids_{export_solid_type}_Terpecah.zip",
            mime="application/zip",
            use_container_width=True,
            type="primary",
        )
        rep_html = generate_geotech_report_html(len(collar_df), int_df, solids, bm_df, solid_method, interp_method)
        st.download_button(
            "📄 Unduh Laporan Teknis Geoteknik (.html / Print PDF)",
            data=rep_html.encode("utf-8"),
            file_name="Laporan_Geotech_Model_3D.html",
            mime="text/html",
            use_container_width=True,
        )

    st.markdown("**Preview 50 Baris Pertama `Geotech_Block_Model_3D.csv` (Siap untuk Software CAD/Tambang & Tahap 2):**")
    st.dataframe(bm_df.head(50), use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# TAB 5: PANDUAN FORMAT CSV & KAMUS KOLOM LOGGING LAPANGAN
# -----------------------------------------------------------------------------
with tabs[4]:
    st.subheader("📖 Panduan Format 4 File CSV Input & Kamus Pengisian Logging Geoteknik")
    st.info(
        "Pastikan nama kolom persis seperti di bawah ini (huruf besar/kecil diperhatikan) dan nilai `BHID` konsisten di keempat file."
    )

    st.markdown("#### 1. Kamus Kolom `COLLAR.csv`, `SURVEY.csv`, dan `LITOLOGI.csv`")
    c_p1, c_p2, c_p3 = st.columns(3)
    with c_p1:
        st.markdown("**`COLLAR.csv`**")
        st.dataframe(pd.DataFrame([
            {"Kolom": "BHID", "Tipe": "Teks", "Contoh": "NESW1"},
            {"Kolom": "X", "Tipe": "Easting (m)", "Contoh": "334746.89"},
            {"Kolom": "Y", "Tipe": "Northing (m)", "Contoh": "9722749.46"},
            {"Kolom": "Z", "Tipe": "Elevasi (m)", "Contoh": "840.29"},
            {"Kolom": "DEPTH", "Tipe": "Max Depth (m)", "Contoh": "20.0"},
        ]), use_container_width=True, hide_index=True)
    with c_p2:
        st.markdown("**`SURVEY.csv`**")
        st.dataframe(pd.DataFrame([
            {"Kolom": "BHID", "Tipe": "Teks", "Contoh": "NESW1"},
            {"Kolom": "DEPTH", "Tipe": "Kedalaman (m)", "Contoh": "20.0"},
            {"Kolom": "AZIMUTH", "Tipe": "0° – 360°", "Contoh": "0"},
            {"Kolom": "DIP", "Tipe": "-90° (vertikal) s/d 0°", "Contoh": "-90"},
        ]), use_container_width=True, hide_index=True)
    with c_p3:
        st.markdown("**`LITOLOGI.csv`**")
        st.dataframe(pd.DataFrame([
            {"Kolom": "BHID", "Tipe": "Teks", "Contoh": "NESW1"},
            {"Kolom": "From", "Tipe": "Meter awal", "Contoh": "0.0"},
            {"Kolom": "To", "Tipe": "Meter akhir", "Contoh": "1.0"},
            {"Kolom": "LITOLOGI", "Tipe": "Kode batuan", "Contoh": "WASTE / ORE / BZ"},
        ]), use_container_width=True, hide_index=True)

    st.markdown("#### 2. Kamus Lengkap `GEOTECH_LOG.csv` (9 Kolom)")
    st.dataframe(pd.DataFrame([
        {"Kolom": "BHID", "Satuan / Format": "Teks", "Keterangan Pengisian": "ID lubang bor (harus sama dengan COLLAR.csv)", "Contoh": "NESW1"},
        {"Kolom": "From", "Satuan / Format": "Meter", "Keterangan Pengisian": "Kedalaman awal interval geoteknik", "Contoh": "0.0"},
        {"Kolom": "To", "Satuan / Format": "Meter", "Keterangan Pengisian": "Kedalaman akhir interval geoteknik", "Contoh": "1.0"},
        {"Kolom": "TCR_pct", "Satuan / Format": "0 – 100 (%)", "Keterangan Pengisian": "Total Core Recovery (%)", "Contoh": "85.5"},
        {"Kolom": "RQD_pct", "Satuan / Format": "0 – 100 (%)", "Keterangan Pengisian": "Rock Quality Designation (panjang inti utuh >= 10 cm)", "Contoh": "52.0"},
        {"Kolom": "UCS_MPa", "Satuan / Format": "MPa (angka)", "Keterangan Pengisian": "Kuat tekan batuan (Lab UCS / konversi Point Load / Schmidt Hammer)", "Contoh": "28.5"},
        {"Kolom": "Joint_Spacing_m", "Satuan / Format": "Meter (angka)", "Keterangan Pengisian": "Jarak rata-rata antar kekar/rekahan (m)", "Contoh": "0.28"},
        {"Kolom": "Joint_Condition", "Satuan / Format": "Teks ATAU Angka (0–30)", "Keterangan Pengisian": "Kondisi kekar Bieniawski 1989 (lihat tabel skor di bawah)", "Contoh": "25 atau Slightly rough, separation <1mm"},
        {"Kolom": "Groundwater_Cond", "Satuan / Format": "Teks ATAU Angka (0–15)", "Keterangan Pengisian": "Kondisi air tanah Bieniawski 1989 (lihat tabel skor di bawah)", "Contoh": "10 atau Damp"},
    ]), use_container_width=True, hide_index=True)

    st.markdown("#### 3. Tabel Skor Resmi Bieniawski (1989) untuk Kolom H (`Joint_Condition`) & Kolom I (`Groundwater_Cond`)")
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.markdown("**Kolom H — `Joint_Condition` (Boleh Isi Angka `0–30` atau Teks):**")
        st.dataframe(pd.DataFrame([
            {"Angka Skor": 30, "Teks Standar": "Very rough, unweathered", "Arti Lapangan": "Sangat kasar, tidak menerus, dinding keras tidak lapuk"},
            {"Angka Skor": 25, "Teks Standar": "Slightly rough, separation <1mm", "Arti Lapangan": "Agak kasar, bukaan < 1 mm, agak lapuk"},
            {"Angka Skor": 20, "Teks Standar": "Slightly rough, separation >1mm", "Arti Lapangan": "Agak kasar, bukaan < 1 mm, sangat lapuk"},
            {"Angka Skor": 10, "Teks Standar": "Slickensided / soft gouge", "Arti Lapangan": "Licin (slickensided) atau isian gouge lunak < 5 mm"},
            {"Angka Skor": 0, "Teks Standar": "Soft gouge >5mm", "Arti Lapangan": "Isian lempung/gouge lunak > 5 mm atau bukaan > 5 mm"},
        ]), use_container_width=True, hide_index=True)
    with g_col2:
        st.markdown("**Kolom I — `Groundwater_Cond` (Boleh Isi Angka `0–15` atau Teks):**")
        st.dataframe(pd.DataFrame([
            {"Angka Skor": 15, "Teks Standar": "Completely dry", "Arti Lapangan": "Kering total (tidak ada rembesan)"},
            {"Angka Skor": 10, "Teks Standar": "Damp", "Arti Lapangan": "Lembab saja (tidak menetes)"},
            {"Angka Skor": 7, "Teks Standar": "Wet", "Arti Lapangan": "Basah (air di permukaan kekar)"},
            {"Angka Skor": 4, "Teks Standar": "Dripping", "Arti Lapangan": "Menetes"},
            {"Angka Skor": 0, "Teks Standar": "Flowing", "Arti Lapangan": "Mengalir deras"},
        ]), use_container_width=True, hide_index=True)

    st.markdown("#### 4. Unduh Template CSV Siap Pakai untuk Tim Lapangan")
    dl1, dl2, dl3, dl4 = st.columns(4)
    dl1.download_button("📥 Template COLLAR.csv", data=collar_df.head(10).to_csv(index=False).encode("utf-8"), file_name="Template_COLLAR.csv", mime="text/csv", use_container_width=True)
    dl2.download_button("📥 Template SURVEY.csv", data=survey_df.head(10).to_csv(index=False).encode("utf-8"), file_name="Template_SURVEY.csv", mime="text/csv", use_container_width=True)
    dl3.download_button("📥 Template LITOLOGI.csv", data=litho_df.head(10).to_csv(index=False).encode("utf-8"), file_name="Template_LITOLOGI.csv", mime="text/csv", use_container_width=True)
    if geotech_df is not None:
        dl4.download_button("📥 Template GEOTECH_LOG.csv", data=geotech_df.head(15).to_csv(index=False).encode("utf-8"), file_name="Template_GEOTECH_LOG.csv", mime="text/csv", use_container_width=True)
