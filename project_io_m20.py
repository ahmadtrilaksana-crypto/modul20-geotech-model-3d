"""
project_io_m20.py — Save & Open Project (.m20art) untuk Modul 20 (GeotechModel3D).
Format file resmi: .m20art (ZIP terkompresi berisi manifest.json + CSV/state pemodelan 3D).
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from typing import Any

import pandas as pd


M20_FORMAT = "M20ART"
M20_VERSION = "1.0"


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _csv_bytes_to_df(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw))


def serialize_m20art(
    project_name: str,
    data_mode: str,
    sidebar_state: dict[str, Any],
    lith_props_df: pd.DataFrame,
    uploaded_drillholes: dict[str, Any] | None = None,
) -> bytes:
    """Kemas seluruh state Modul 20 menjadi bytes file .m20art."""
    buf = io.BytesIO()
    manifest = {
        "format": M20_FORMAT,
        "version": M20_VERSION,
        "owner": "Ahmad Raymond Trilaksana",
        "project_name": project_name or "GeotechModel3D_M20",
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_mode": data_mode,
        "sidebar": sidebar_state,
        "has_uploaded_drillholes": bool(uploaded_drillholes),
    }

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        zf.writestr("params/lith_props_df.csv", _df_to_csv_bytes(lith_props_df))

        if uploaded_drillholes:
            for k in ["collar", "survey", "lithology", "geotech"]:
                df_k = uploaded_drillholes.get(k)
                if isinstance(df_k, pd.DataFrame):
                    zf.writestr(f"data/{k}.csv", _df_to_csv_bytes(df_k))

    return buf.getvalue()


def deserialize_m20art(raw_bytes: bytes) -> dict[str, Any]:
    """Baca dan validasi file .m20art menjadi dict state siap pakai."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names:
            raise ValueError("File bukan format .m20art yang valid (manifest.json tidak ditemukan).")

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if manifest.get("format") != M20_FORMAT:
            raise ValueError(f"Format tidak dikenali: {manifest.get('format')}")

        lith_props_df = (
            _csv_bytes_to_df(zf.read("params/lith_props_df.csv"))
            if "params/lith_props_df.csv" in names
            else None
        )

        uploaded_drillholes: dict[str, Any] | None = None
        if "data/collar.csv" in names and "data/survey.csv" in names and "data/lithology.csv" in names:
            uploaded_drillholes = {
                "collar": _csv_bytes_to_df(zf.read("data/collar.csv")),
                "survey": _csv_bytes_to_df(zf.read("data/survey.csv")),
                "lithology": _csv_bytes_to_df(zf.read("data/lithology.csv")),
                "geotech": (
                    _csv_bytes_to_df(zf.read("data/geotech.csv"))
                    if "data/geotech.csv" in names
                    else None
                ),
            }

    return {
        "manifest": manifest,
        "lith_props_df": lith_props_df,
        "uploaded_drillholes": uploaded_drillholes,
    }
