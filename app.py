"""Q-Trend Filter — Streamlit Multi-Asset Quad Trend Scanner v2.0.

Combines Camarilla Filter's Definedge/Upstox auth, live LTP (WebSocket + REST),
daily NSE.json auto-updater, and NSE Bhavcopy fetchers/uploaders with the full
Q-Trend Scanner v2.0 Pine Script v6 logic for Spot & Indices and Options.
"""

from __future__ import annotations

import html as html_lib
import json
import os
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import streamlit as st

from broker_api import (
    fetch_candles_aliceblue,
    fetch_candles_batch,
    fetch_candles_definedge,
    fetch_candles_upstox,
    fetch_intraday_update_batch,
    fetch_ltp,
    get_aliceblue_login_url,
    load_disk_candle_if_exists,
    login_aliceblue_get_session,
    login_definedge_step1,
    login_definedge_step2,
    resample_ohlcv,
)


def _key_field(provider: str) -> str:
    if provider == "Upstox":
        return "upstox_key"
    if provider == "AliceBlue":
        return "aliceblue_key"
    return "definedge_key"
from nse_data import (
    FILES,
    NSE_JSON_PATH,
    download_nse_json,
    ensure_fresh_nse_json,
    extract_cm_ohlc_from_bhavcopy,
    fetch_nse_bhavcopy_range,
    fetch_single_nse_bhavcopy,
    get_ist_now,
    load_api_creds,
    load_ltp_cache,
    load_meta,
    load_nse_instruments,
    process_fo_bhavcopy,
    process_uploaded_files,
    resolve_benchmark_instrument,
    resolve_index_instruments,
    resolve_stock_instruments,
    save_api_creds,
    save_ltp_cache,
    save_meta,
)
from qtrend import (
    HTF_OPTIONS,
    PERIOD_OPTIONS,
    SCAN_TF_OPTIONS,
    SORT_OPTIONS,
    STOCK_GROUPS,
    _ts_to_epoch_ns,
    analyze_symbol_from_candles,
    analyze_symbol_from_ohlc,
    build_hover_chart_data,
    build_workbench_chart_data,
    compute_value_table_metrics,
    compute_vt_metrics_fast,
    fast_resample_ohlcv,
    sort_scanner_df,
)

_LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.svg")
_LOGO_SVG_INLINE = ""
if os.path.exists(_LOGO_PATH):
    try:
        with open(_LOGO_PATH, "r", encoding="utf-8") as _lf:
            _LOGO_SVG_INLINE = _lf.read().replace('width="64" height="64"', 'width="42" height="42"')
    except Exception:
        _LOGO_SVG_INLINE = ""

st.set_page_config(
    page_title="Q-Trend Filter",
    page_icon=_LOGO_PATH if os.path.exists(_LOGO_PATH) else "📈",
    layout="wide",
)

# =====================================================================
# THEME SYSTEM (Mirrors Camarilla Filter automatic Light / Dark theming)
# =====================================================================
THEMES = {
    "light": {
        "sidebar_bg": "#f0f2f6",
        "surface": "#ffffff",
        "surface_alt": "#f1f5f9",
        "border": "#e2e8f0",
        "text": "#0f172a",
        "muted": "#64748b",
        "topbar_grad": "linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%)",
        "pill_bg": "#ffffff",
        "pill_text": "#334155",
        "live_bg": "#ecfdf5",
        "live_border": "#a7f3d0",
        "live_text": "#065f46",
        "cached_bg": "#fffbeb",
        "cached_border": "#fde68a",
        "cached_text": "#92400e",
        "mode_bg": "#eff6ff",
        "mode_border": "#bfdbfe",
        "mode_text": "#1e40af",
        "dte_bg": "#dbeafe",
        "dte_text": "#1d4ed8",
        "green_bg": "rgba(16, 185, 129, 0.12)",
        "red_bg": "rgba(239, 68, 68, 0.12)",
        "gray_bg": "rgba(148, 163, 184, 0.20)",
        "yellow_bg": "rgba(250, 204, 21, 0.24)",
        "purple_bg": "rgba(168, 85, 247, 0.28)",
        "kpi_green": "#059669",
        "kpi_red": "#dc2626",
        "kpi_blue": "#0284c7",
        "kpi_purple": "#7e22ce",
    },
    "dark": {
        "sidebar_bg": "#262730",
        "surface": "#111827",
        "surface_alt": "#1e293b",
        "border": "#1f2937",
        "text": "#f1f5f9",
        "muted": "#94a3b8",
        "topbar_grad": "linear-gradient(135deg, #111827 0%, #0f172a 100%)",
        "pill_bg": "#1e293b",
        "pill_text": "#e2e8f0",
        "live_bg": "#064e3b",
        "live_border": "#065f46",
        "live_text": "#6ee7b7",
        "cached_bg": "#451a03",
        "cached_border": "#92400e",
        "cached_text": "#fcd34d",
        "mode_bg": "#172554",
        "mode_border": "#1e40af",
        "mode_text": "#93c5fd",
        "dte_bg": "#1e3a8a",
        "dte_text": "#bfdbfe",
        "green_bg": "rgba(16, 185, 129, 0.18)",
        "red_bg": "rgba(239, 68, 68, 0.18)",
        "gray_bg": "rgba(148, 163, 184, 0.22)",
        "yellow_bg": "rgba(250, 204, 21, 0.24)",
        "purple_bg": "rgba(168, 85, 247, 0.35)",
        "kpi_green": "#34d399",
        "kpi_red": "#f87171",
        "kpi_blue": "#38bdf8",
        "kpi_purple": "#c084fc",
    },
}


def get_active_theme_mode() -> str:
    try:
        st_theme = getattr(getattr(st.context, "theme", None), "type", None)
    except Exception:
        st_theme = None
    return st_theme if st_theme in ("light", "dark") else "light"


def inject_theme_css(theme_mode: str) -> None:
    t = THEMES.get(theme_mode, THEMES["light"])
    ready_badge_svg = (
        "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E"
        "%3Cdefs%3E%3ClinearGradient id='g' x1='0%25' y1='0%25' x2='100%25' y2='100%25'%3E"
        "%3Cstop offset='0%25' stop-color='%2334d399'/%3E%3Cstop offset='100%25' stop-color='%23059669'/%3E"
        "%3C/linearGradient%3E%3C/defs%3E"
        "%3Cpath fill='url(%23g)' d='M23 12l-2.44-2.79.34-3.69-3.61-.82-1.89-3.2L12 2.96 8.6 1.5 "
        "6.71 4.69 3.1 5.5l.34 3.7L1 12l2.44 2.79-.34 3.7 3.61.82 1.89 3.2L12 21.04l3.4 1.46 "
        "1.89-3.2 3.61-.82-.34-3.69L23 12z'/%3E"
        "%3Cpath fill='none' stroke='%23ffffff' stroke-width='2.4' stroke-linecap='round' "
        "stroke-linejoin='round' d='M8.6 12.3l2.3 2.3 4.8-5'/%3E%3C/svg%3E"
    )
    badge_selectors = []
    if os.path.exists(FILES["FO_Bhavcopy"]):
        badge_selectors.append(".st-key-chk_ctrl_options_uploads label p")
    if os.path.exists(FILES["CM_Bhavcopy"]):
        badge_selectors.append(".st-key-chk_ctrl_spot_uploads label p")
    ready_badge_css = ""
    if badge_selectors:
        p_sel = ", ".join(badge_selectors)
        after_sel = ", ".join(f"{s}::after" for s in badge_selectors)
        ready_badge_css = (
            f"{p_sel} {{ display: inline-flex !important; align-items: center !important; gap: 7px !important; }}\n"
            f"{after_sel} {{ content: ''; display: inline-block; width: 18px; height: 18px; flex-shrink: 0; "
            f"background-image: url(\"{ready_badge_svg}\"); background-size: contain; background-repeat: no-repeat; "
            f"filter: drop-shadow(0 1px 4px rgba(16, 185, 129, 0.45)); }}"
        )
    st.markdown(f"""
<style>
    hr {{ margin-top: 0.45em !important; margin-bottom: 0.45em !important; }}
    .block-container {{
        padding-top: 2.1rem !important;
        padding-bottom: 1.0rem !important;
        max-width: 100% !important;
    }}
    header[data-testid="stHeader"] {{
        background-color: transparent !important;
        z-index: 99 !important;
    }}
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {{
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    div[data-testid="stDataFrame"] {{
        font-weight: 600 !important;
        border-radius: 10px;
    }}

    /* Docked Right Filter Sidebar */
    .st-key-right_filter_sidebar {{
        position: fixed !important;
        top: 0 !important;
        right: 0 !important;
        width: 320px !important;
        height: 100vh !important;
        overflow-y: auto !important;
        z-index: 998 !important;
        background-color: {t['sidebar_bg']} !important;
        border-left: 1px solid {t['border']} !important;
        padding: 3.3rem 1rem 1.5rem 1rem !important;
        box-shadow: -4px 0 18px rgba(15, 23, 42, 0.08) !important;
        transition: transform 0.2s ease, opacity 0.2s ease !important;
    }}
    body:has(#qf-filter-toggle-cb:checked) .st-key-right_filter_sidebar {{
        transform: translateX(100%) !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }}
    @media (min-width: 700px) {{
        body:not(:has(#qf-filter-toggle-cb:checked)):has(.st-key-right_filter_sidebar) .block-container {{
            padding-right: 340px !important;
        }}
        body:has(#qf-filter-toggle-cb:checked):has(.st-key-right_filter_sidebar) .block-container {{
            padding-right: 3.5rem !important;
        }}
    }}
    .qf-sidebar-arrow-btn {{
        background: transparent;
        border: none;
        border-radius: 0.5rem;
        padding: 0.25rem;
        width: 2.25rem;
        height: 2.25rem;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        color: {t['muted']};
        cursor: pointer;
    }}
    .qf-sidebar-arrow-btn:hover {{
        background: rgba(151, 166, 195, 0.18);
        color: {t['text']};
    }}
    .qf-material-icon {{
        font-family: "Material Symbols Rounded";
        font-weight: 400;
        font-size: 1.5rem;
        line-height: 1;
        user-select: none;
    }}
    .qf-filter-expand-btn {{
        position: fixed !important;
        top: 3.35rem !important;
        right: 0.75rem !important;
        z-index: 998 !important;
    }}
    body:not(:has(#qf-filter-toggle-cb:checked)) .qf-filter-expand-btn {{ display: none !important; }}
    body:has(#qf-filter-toggle-cb:checked) .qf-filter-expand-btn {{ display: inline-flex !important; }}

    /* Top Header Card */
    .qf-topbar {{
        background: {t['topbar_grad']};
        border: 1px solid {t['border']};
        border-radius: 14px;
        padding: 13px 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
        margin-bottom: 0.75rem;
    }}
    .qf-title {{
        margin: 0;
        color: {t['text']};
        font-size: 1.48rem;
        font-weight: 700;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }}
    .qf-subtitle {{
        color: {t['muted']};
        font-size: 0.8rem;
        font-weight: 500;
        margin-top: 2px;
    }}
    .qf-badges {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-left: auto;
    }}
    .qf-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.81rem;
        font-weight: 600;
        border: 1px solid {t['border']};
        background: {t['pill_bg']};
        color: {t['pill_text']};
        white-space: nowrap;
    }}
    .qf-pill-live {{ background: {t['live_bg']}; border-color: {t['live_border']}; color: {t['live_text']}; }}
    .qf-pill-cached {{ background: {t['cached_bg']}; border-color: {t['cached_border']}; color: {t['cached_text']}; }}
    .qf-pill-mode {{ background: {t['mode_bg']}; border-color: {t['mode_border']}; color: {t['mode_text']}; }}
    .qf-dte-chip {{
        background: {t['dte_bg']};
        color: {t['dte_text']};
        padding: 1px 7px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
    }}
    .qf-meta-row {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        color: {t['muted']};
        font-size: 0.85rem;
        margin: 0.15rem 0 0.35rem 0;
    }}
    .qf-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
    .qf-dot-live {{ background: #10b981; animation: qfPulse 2s infinite; }}
    .qf-dot-cached {{ background: #f59e0b; }}
    @keyframes qfPulse {{
        0% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }}
        70% {{ box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }}
    }}

    /* Chips & KPI Strip */
    .qf-active-bar {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 0.45rem;
    }}
    .qf-chip {{
        display: inline-flex;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: {t['surface_alt']};
        border: 1px solid {t['border']};
        color: {t['pill_text']};
    }}
    .qf-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 10px;
        margin: 0.3rem 0 0.75rem 0;
    }}
    @media (max-width: 1180px) {{
        .qf-kpi-grid {{
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        }}
    }}
    .qf-kpi-card {{
        background: {t['surface']};
        border: 1px solid {t['border']};
        border-radius: 10px;
        padding: 10px 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }}
    .qf-kpi-label {{
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {t['muted']};
        margin-bottom: 3px;
    }}
    .qf-kpi-value {{
        font-size: 1.22rem;
        font-weight: 700;
        color: {t['text']};
        line-height: 1.25;
    }}
    .qf-kpi-sub {{ font-size: 0.75rem; color: {t['muted']}; margin-top: 2px; font-weight: 500; }}

    /* Aligned Section Header Cards + CSV Button Row */
    .st-key-qt_tabs_refresh_bar {{
        display: flex !important;
        flex-direction: row !important;
        justify-content: flex-end !important;
        align-items: center !important;
        height: 0 !important;
        overflow: visible !important;
        margin: 0 0 -1rem 0 !important;
        padding: 0 !important;
        position: relative !important;
        z-index: 25 !important;
    }}
    .st-key-qt_tabs_refresh_bar > div {{
        width: auto !important;
        flex: 0 0 auto !important;
    }}
    .st-key-qt_tabs_refresh_bar div[data-testid="stButton"] {{
        margin: 0 !important;
        transform: translateY(38px) !important;
    }}
    .st-key-qt_tabs_refresh_bar div[data-testid="stButton"] > button {{
        height: 28px !important;
        min-height: 28px !important;
        padding: 0 12px !important;
        font-size: 12px !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        white-space: nowrap !important;
        border: 1px solid {t['border']} !important;
        background: {t['surface']} !important;
        color: {t['text']} !important;
        box-shadow: 0 1px 3px rgba(15,23,42,0.06) !important;
    }}
    .st-key-qt_tabs_refresh_bar div[data-testid="stButton"] > button:hover {{
        border-color: #2563eb !important;
        color: #2563eb !important;
    }}
    .st-key-hdr_row_qt_fo_ce,
    .st-key-hdr_row_qt_fo_pe,
    .st-key-hdr_row_qt_stocks,
    .st-key-hdr_row_qt_indices,
    .st-key-hdr_row_qt_hawkeye {{
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: center !important;
        gap: 8px !important;
        width: 100% !important;
        margin: 0.15rem 0 0.35rem 0 !important;
    }}
    .st-key-hdr_row_qt_fo_ce > [data-testid="stElementContainer"],
    .st-key-hdr_row_qt_fo_pe > [data-testid="stElementContainer"],
    .st-key-hdr_row_qt_stocks > [data-testid="stElementContainer"],
    .st-key-hdr_row_qt_indices > [data-testid="stElementContainer"],
    .st-key-hdr_row_qt_hawkeye > [data-testid="stElementContainer"] {{
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        align-self: center !important;
        height: 44px !important;
    }}
    .st-key-hdr_row_qt_fo_ce > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_qt_fo_pe > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_qt_stocks > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_qt_indices > [data-testid="stElementContainer"]:first-child,
    .st-key-hdr_row_qt_hawkeye > [data-testid="stElementContainer"]:first-child {{
        flex: 1 1 0% !important;
        width: auto !important;
        min-width: 0 !important;
    }}
    .st-key-hdr_row_qt_fo_ce > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_qt_fo_pe > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_qt_stocks > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_qt_indices > [data-testid="stElementContainer"]:last-child,
    .st-key-hdr_row_qt_hawkeye > [data-testid="stElementContainer"]:last-child {{
        flex: 0 0 auto !important;
        width: auto !important;
    }}
    .st-key-hdr_row_qt_fo_ce [data-testid="stMarkdown"],
    .st-key-hdr_row_qt_fo_pe [data-testid="stMarkdown"],
    .st-key-hdr_row_qt_stocks [data-testid="stMarkdown"],
    .st-key-hdr_row_qt_indices [data-testid="stMarkdown"],
    .st-key-hdr_row_qt_hawkeye [data-testid="stMarkdown"],
    .st-key-hdr_row_qt_fo_ce [data-testid="stMarkdownContainer"],
    .st-key-hdr_row_qt_fo_pe [data-testid="stMarkdownContainer"],
    .st-key-hdr_row_qt_stocks [data-testid="stMarkdownContainer"],
    .st-key-hdr_row_qt_indices [data-testid="stMarkdownContainer"],
    .st-key-hdr_row_qt_hawkeye [data-testid="stMarkdownContainer"] {{
        margin: 0 !important;
        padding: 0 !important;
        width: 100% !important;
        display: flex !important;
        align-items: center !important;
        line-height: 1 !important;
    }}
    .st-key-hdr_row_qt_fo_ce div[data-testid="stDownloadButton"],
    .st-key-hdr_row_qt_fo_pe div[data-testid="stDownloadButton"],
    .st-key-hdr_row_qt_stocks div[data-testid="stDownloadButton"],
    .st-key-hdr_row_qt_indices div[data-testid="stDownloadButton"],
    .st-key-hdr_row_qt_hawkeye div[data-testid="stDownloadButton"] {{
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        flex: 0 0 auto !important;
        height: 44px !important;
    }}
    .st-key-hdr_row_qt_fo_ce div[data-testid="stDownloadButton"] > button,
    .st-key-hdr_row_qt_fo_pe div[data-testid="stDownloadButton"] > button,
    .st-key-hdr_row_qt_stocks div[data-testid="stDownloadButton"] > button,
    .st-key-hdr_row_qt_indices div[data-testid="stDownloadButton"] > button,
    .st-key-hdr_row_qt_hawkeye div[data-testid="stDownloadButton"] > button {{
        height: 44px !important;
        min-height: 44px !important;
        line-height: 1 !important;
        box-sizing: border-box !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        padding: 0 14px !important;
        margin: 0 !important;
        white-space: nowrap !important;
        border-radius: 10px !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05) !important;
    }}
    .qf-section-hdr {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        width: 100%;
        height: 44px;
        min-height: 44px;
        box-sizing: border-box;
        padding: 0 14px;
        border-radius: 10px;
        border: 1px solid {t['border']};
        background: {t['surface']};
        margin: 0;
        font-weight: 700;
        font-size: 0.98rem;
        color: {t['text']};
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }}
    .qf-section-hdr-ce {{
        border-left: 4px solid {t['kpi_green']};
        background: linear-gradient(90deg, {t['live_bg']} 0%, {t['surface']} 55%);
    }}
    .qf-section-hdr-pe {{
        border-left: 4px solid {t['kpi_red']};
        background: linear-gradient(90deg, {t['red_bg']} 0%, {t['surface']} 55%);
    }}
    .qf-section-hdr-spot {{
        border-left: 4px solid {t['kpi_blue']};
        background: linear-gradient(90deg, {t['mode_bg']} 0%, {t['surface']} 55%);
    }}
    .qf-count-pill {{
        background: {t['surface_alt']};
        border: 1px solid {t['border']};
        color: {t['pill_text']};
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        white-space: nowrap;
    }}
    .qf-count-pill-ce {{
        background: {t['live_bg']};
        border-color: {t['live_border']};
        color: {t['live_text']};
    }}
    .qf-count-pill-pe {{
        background: {t['red_bg']};
        border-color: {t['kpi_red']};
        color: {t['kpi_red']};
    }}
    .qf-count-pill-spot {{
        background: {t['mode_bg']};
        border-color: {t['mode_border']};
        color: {t['mode_text']};
    }}
    .qf-vt-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
        margin-top: 0.25rem;
    }}
    .qf-vt-table th, .qf-vt-table td {{
        border: 1px solid {t['border']};
        padding: 6px 12px;
        text-align: center;
        font-weight: 600;
    }}
    .qf-vt-table th {{
        background: {t['surface_alt']};
        color: {t['text']};
    }}
    {ready_badge_css}
</style>
""", unsafe_allow_html=True)


THEME_MODE = get_active_theme_mode()
THEME = THEMES[THEME_MODE]
inject_theme_css(THEME_MODE)


def render_header(
    provider: Optional[str] = None,
    is_live: bool = False,
    data_mode: str = "",
    bench_ok: bool = False,
    target_exp=None,
) -> None:
    now_str = get_ist_now().strftime("%H:%M:%S")
    feed_pill = ""
    if provider:
        if is_live:
            feed_pill = (
                f'<span class="qf-pill qf-pill-live">'
                f'<span class="qf-dot qf-dot-live"></span>Live: {provider}</span>'
            )
        else:
            feed_pill = (
                f'<span class="qf-pill qf-pill-cached">'
                f'<span class="qf-dot qf-dot-cached"></span>{provider}: EOD / Offline</span>'
            )
    mode_pill = f'<span class="qf-pill qf-pill-mode">{data_mode}</span>' if data_mode else ""
    rs_pill = (
        '<span class="qf-pill qf-pill-live">RS: NIFTY ✓</span>'
        if bench_ok
        else '<span class="qf-pill">RS: NIFTY —</span>'
    )
    exp_pill = ""
    if target_exp is not None:
        exp_date = pd.to_datetime(target_exp).date()
        days_left = max(0, (exp_date - get_ist_now().date()).days)
        exp_str = target_exp.strftime("%d-%b-%Y") if hasattr(target_exp, "strftime") else str(target_exp)
        exp_pill = (
            f'<span class="qf-pill qf-pill-mode" style="gap:8px;">'
            f'<span class="qf-dte-chip">{days_left} DTE</span>'
            f'<span>📅 {exp_str}</span></span>'
        )
    time_pill = f'<span class="qf-pill">🕒 {now_str} IST</span>'

    logo_html = (
        f'<div style="width:42px;height:42px;flex:0 0 42px;line-height:0;display:flex;align-items:center;">{_LOGO_SVG_INLINE}</div>'
        if _LOGO_SVG_INLINE
        else ""
    )
    badges_html = "".join(p for p in (mode_pill, rs_pill, feed_pill, exp_pill, time_pill) if p)
    st.markdown(
        f'<div class="qf-topbar">'
        f'<div style="display:flex;align-items:center;gap:12px;min-width:0;">'
        f'{logo_html}'
        f'<div style="min-width:0;">'
        f'<div class="qf-title">Q-Trend Filter</div>'
        f'<div class="qf-subtitle">Real-Time Quad Trend, Momentum &amp; Breakout Radar · Live Spot, Indices &amp; Options</div>'
        f'</div>'
        f'</div>'
        f'<div class="qf-badges">{badges_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# =====================================================================
# DEFAULT Q-TREND SCANNER SETTINGS (Matches Q-Trend.txt v2.0)
# =====================================================================
DEFAULT_FILTERS: Dict[str, Any] = {
    "search": "",
    "scan_tf": "5",
    "htf_tf": "15",
    "use_stock_group": False,
    "group_sel": "High Alpha 1",
    "sort_by": "Percentage",
    "bo_period": "PD",
    "bo_candle_size": 0.25,
    "cr_back_days": 0,
    "st_cr_back_days": 0,
    # Filter Settings
    "dx_both_st_cross": True,
    "hl_st_cr": False,
    "use_st_flt": False,
    "use_rsi_flt": False,
    "rsi_min": 60.0,
    "rsi_max": 70.0,
    "use_time_flt": False,
    "time_start": 1430,
    "time_end": 1530,
    "use_ltp_flt": True,
    "ltp_flt_val": 1500.0,
    # Design / Columns
    "show_vt": False,
    "preload_htf": False,
    "show_stock_tb": True,
    "show_idx_tb": False,
    "show_ltp": True,
    "show_pct_col": True,
    "show_rsi_col": True,
    "show_obv_col": True,
    "show_st_diff_col": True,
    "st_diff_mult": "3",
    "show_st_cr_col": True,
    "show_TZero": True,
    "show_bo_col": True,
    "time_rows_filled": False,
    # Hover Chart Mode
    "hc_chart_mode": True,
    "hc_double_chart": False,
    "hc_show_cloud": False,
    "hc_show_mini_tbl": False,
    "hc_show_rsi": True,
    "hc_show_obv": True,
    "hc_show_rs": True,
    "hc_show_price_line": True,
    "hc_bars": 65,
    "hc_width": 440,
    # Options-only
    "layout": "↔️ Split",
    "min_strike": "1000",
    "max_lot": "300",
    "chk_tv": True,
    "chk_tp": True,
    "chk_broker": False,
    "fo_chk_tv": True,
    "fo_chk_tp": True,
    "fo_chk_broker": False,
    "eq_chk_tv": True,
    "eq_chk_tp": True,
    "eq_chk_broker": False,
    "he_chk_tv": False,
    "he_chk_tp": False,
    "he_chk_broker": False,
}


def render_filter_sidebar(show_options_controls: bool = False, active_segment: str = "fo") -> Dict[str, Any]:
    """Docked right sidebar containing all Q-Trend Scanner v2.0 filters & columns."""
    if "qt_filters" not in st.session_state:
        st.session_state["qt_filters"] = dict(DEFAULT_FILTERS)
    sf = st.session_state["qt_filters"]

    with st.container(key="right_filter_sidebar"):
        dh_arrow, dh_title, dh_reset = st.columns([0.55, 2.15, 0.75], vertical_alignment="center")
        with dh_arrow:
            st.html(
                '<label for="qf-filter-toggle-cb" class="qf-sidebar-arrow-btn" '
                'title="Collapse Filters sidebar"><span class="qf-material-icon">'
                'keyboard_double_arrow_right</span></label>'
            )
        dh_title.markdown('<div style="font-size:1.1rem;font-weight:700;white-space:nowrap;">🎛️ Scanner Filters</div>', unsafe_allow_html=True)
        if dh_reset.button("↺", key="qt_reset_filters_btn", help="Reset filters", width="stretch"):
            st.session_state["qt_filters"] = dict(DEFAULT_FILTERS)
            for k in list(st.session_state.keys()):
                if k.startswith("qtw_"):
                    st.session_state.pop(k, None)
            st.rerun()

        st.markdown("---")
        search = st.text_input(
            "🔍 Search",
            value=sf["search"],
            placeholder="Symbol...",
            key="qtw_search",
        )

        seg_p = active_segment if active_segment in ("fo", "eq", "he", "ch") else "fo"
        is_he = seg_p in ("he", "ch")

        if show_options_controls:
            if not is_he:
                layout_opts = ["↔️ Split", "📈 CE Max", "📉 PE Max"]
                layout_view = st.radio(
                    "Layout",
                    options=layout_opts,
                    index=layout_opts.index(sf["layout"]) if sf.get("layout") in layout_opts else 0,
                    key="qtw_layout",
                )
            else:
                layout_view = sf.get("layout", "↔️ Split")
            st.caption("Options Filters")
            om1, om2 = st.columns(2)
            min_strike = om1.text_input("Min Strike", value=str(sf.get("min_strike", "1000")), key="qtw_min_strike")
            max_lot = om2.text_input("📦 Max Lot", value=str(sf.get("max_lot", "300")), key="qtw_max_lot")
        else:
            layout_view = sf.get("layout", "↔️ Split")
            min_strike = str(sf.get("min_strike", "1000"))
            max_lot = str(sf.get("max_lot", "300"))

        st.caption("Scan Settings")

        def _on_toggle_stock_group() -> None:
            if st.session_state.get("qtw_use_group"):
                st.session_state["_fo_scope_choice"] = "Selected Group"
                st.session_state["_spot_scope_choice"] = "Selected Group"
                st.session_state["_he_scope_choice"] = "Selected Group"
                st.session_state["fo_scope_radio_grp"] = "Selected Group"
                st.session_state["spot_scope_radio_grp"] = "Selected Group"
                st.session_state["he_scope_radio_grp"] = "Selected Group"

        use_stock_group = st.checkbox(
            "Stock Group",
            value=bool(sf.get("use_stock_group", False)),
            help="Turn ON to enable the Stock Group selector and automatically switch to 'Selected Group' scope alongside All F&O / All Spot.",
            on_change=_on_toggle_stock_group,
            key="qtw_use_group",
        )
        if use_stock_group:
            g_list = list(STOCK_GROUPS.keys()) + ["All Groups"]
            group_sel = st.selectbox(
                "Select Group",
                options=g_list,
                index=g_list.index(sf["group_sel"]) if sf["group_sel"] in g_list else 0,
                help="Sector/alpha stock basket used when 'Selected Group' scope is active.",
                key="qtw_group",
            )
        else:
            group_sel = sf.get("group_sel", "High Alpha 1")

        if not show_options_controls:
            lt1, lt2 = st.columns([1.25, 0.95], vertical_alignment="center")
            use_ltp_flt = lt1.checkbox("LTP Abv", value=bool(sf["use_ltp_flt"]), key="qtw_flt_ltp")
            _ltp_default = f"{float(sf['ltp_flt_val']):g}"
            _ltp_raw = lt2.text_input(
                "Min LTP", value=_ltp_default,
                label_visibility="collapsed", key="qtw_ltp_val_txt",
            ).strip()
            try:
                ltp_flt_val = float(_ltp_raw) if _ltp_raw else 0.0
            except ValueError:
                ltp_flt_val = float(sf["ltp_flt_val"])
        else:
            use_ltp_flt = bool(sf["use_ltp_flt"])
            ltp_flt_val = float(sf["ltp_flt_val"])

        if not is_he:
            ht1, ht2 = st.columns([1.25, 0.95], vertical_alignment="center")
            preload_htf = ht1.checkbox(
                "Preload HTF",
                value=bool(sf.get("preload_htf", False)),
                help="Loads HTF candles for all visible rows so hovering any Symbol shows both Chart TF & HTF instantly (resampled in RAM for 15/30/60, disk-cached for D).",
                key="qtw_preload_htf",
            )
            htf_tf = ht2.selectbox(
                "HTF",
                options=HTF_OPTIONS,
                index=HTF_OPTIONS.index(sf["htf_tf"]) if sf["htf_tf"] in HTF_OPTIONS else HTF_OPTIONS.index("15"),
                help="Higher Timeframe shown in the hover Q-Trend Value Table & Double Chart.",
                label_visibility="collapsed",
                key="qtw_htf",
            )
            c1, c2 = st.columns(2)
            scan_tf = c1.selectbox(
                "Scan TF",
                options=SCAN_TF_OPTIONS,
                index=SCAN_TF_OPTIONS.index(sf["scan_tf"]) if sf["scan_tf"] in SCAN_TF_OPTIONS else SCAN_TF_OPTIONS.index("5"),
                key="qtw_tf",
            )
            sort_by = c2.selectbox(
                "Sort By",
                options=SORT_OPTIONS,
                index=SORT_OPTIONS.index(sf["sort_by"]) if sf["sort_by"] in SORT_OPTIONS else 0,
                key="qtw_sort",
            )
            b1, b2 = st.columns(2)
            bo_period = b1.selectbox(
                "BO High/Low",
                options=PERIOD_OPTIONS,
                index=PERIOD_OPTIONS.index(sf["bo_period"]) if sf["bo_period"] in PERIOD_OPTIONS else 0,
                key="qtw_bo_p",
            )
            bo_candle_size = b2.number_input(
                "BO Body (%)",
                min_value=0.0, max_value=20.0, value=float(sf["bo_candle_size"]),
                step=0.05, format="%.2f",
                key="qtw_bo_sz",
            )
            bd1, bd2 = st.columns(2)
            cr_back_days = bd1.number_input(
                "T-Zero Back",
                min_value=0, max_value=28, value=int(sf["cr_back_days"]),
                step=1,
                help="Previous trading days for T-Zero column (0 = Today).",
                key="qtw_tz_bd",
            )
            st_cr_back_days = bd2.number_input(
                "DX-Trend Back",
                min_value=0, max_value=28, value=int(sf["st_cr_back_days"]),
                step=1,
                help="Previous trading days for DX-Trend column (0 = Today).",
                key="qtw_dx_bd",
            )

            st.markdown("---")
            st.caption("Filter Settings")
            dx_both_st_cross = st.checkbox(
                "DX-Trend: ST Cross Mode",
                value=bool(sf.get("dx_both_st_cross", True)),
                help="ON = ST(10,1) crossing ST(10,3) line crossover. OFF = Price crossing ST(10,3) flip.",
                key="qtw_dx_cross_mode",
            )
            use_st_flt = st.checkbox(
                "Show Only +/- Both ST",
                value=bool(sf["use_st_flt"]),
                help="Only show symbols where price is above both Supertrends or below both Supertrends.",
                key="qtw_st_flt",
            )
            hl_st_cr = st.checkbox(
                "Recent Time Highlight (DX-Trend)",
                value=bool(sf["hl_st_cr"]),
                help="ON = Yellow highlight recent DX-Trend time; OFF = T-Zero time (2m ≤ 6m, 3m ≤ 9m, 5m ≤ 15m, 10m ≤ 20m, 15m ≤ 30m).",
                key="qtw_hl_dx",
            )

            use_rsi_flt = st.checkbox(
                "RSI B/w (Purple Highlight)",
                value=bool(sf["use_rsi_flt"]),
                key="qtw_use_rsi",
            )
            r1, r2 = st.columns(2)
            rsi_min = r1.number_input("RSI Min", value=float(sf["rsi_min"]), step=1.0, key="qtw_rsi_min")
            rsi_max = r2.number_input("RSI Max", value=float(sf["rsi_max"]), step=1.0, key="qtw_rsi_max")

            use_time_flt = st.checkbox(
                "T-Zero Time Range (HHMM)",
                value=bool(sf["use_time_flt"]),
                key="qtw_use_time",
            )
            tm1, tm2 = st.columns(2)
            time_start = tm1.number_input("Start", min_value=0, max_value=2359, value=int(sf["time_start"]), step=5, key="qtw_t_start")
            time_end = tm2.number_input("End", min_value=0, max_value=2359, value=int(sf["time_end"]), step=5, key="qtw_t_end")

            st.markdown("---")
            st.caption("Table Display")
            if not show_options_controls:
                d1, d2 = st.columns(2)
                show_stock_tb = d1.checkbox("Stocks Table", value=bool(sf["show_stock_tb"]), key="qtw_tb_stock")
                show_idx_tb = d2.checkbox("Indices Table", value=bool(sf["show_idx_tb"]), key="qtw_tb_idx")
            else:
                show_stock_tb = bool(sf["show_stock_tb"])
                show_idx_tb = bool(sf["show_idx_tb"])
            show_vt = False

            c_a, c_b = st.columns(2)
            show_ltp = c_a.checkbox("Show LTP", value=bool(sf["show_ltp"]), key="qtw_ltp")
            show_pct_col = c_b.checkbox("Show % CHG", value=bool(sf["show_pct_col"]), key="qtw_pct")
            c_c, c_d = st.columns(2)
            show_rsi_col = c_c.checkbox("Show RSI", value=bool(sf["show_rsi_col"]), key="qtw_rsi")
            show_obv_col = c_d.checkbox("Show OBV", value=bool(sf["show_obv_col"]), key="qtw_obv")
            sd1, sd2 = st.columns([1.25, 0.95], vertical_alignment="center")
            show_st_diff_col = sd1.checkbox(
                "Show Diff ST",
                value=bool(sf.get("show_st_diff_col", True)),
                help="Shows % distance of LTP from ST(10,3) or ST(10,1). Green = above ST, Red = below ST.",
                key="qtw_st_diff_chk",
            )
            _st_mult_opts = ["3", "1"]
            _cur_st_mult = str(sf.get("st_diff_mult", "3"))
            st_diff_mult = sd2.selectbox(
                "ST Mult",
                options=_st_mult_opts,
                index=_st_mult_opts.index(_cur_st_mult) if _cur_st_mult in _st_mult_opts else 0,
                format_func=lambda m: f"ST({m})",
                label_visibility="collapsed",
                key="qtw_st_diff_mult",
            )
            c_e, c_f = st.columns(2)
            show_st_cr_col = c_e.checkbox("Show DX-Trend", value=bool(sf["show_st_cr_col"]), key="qtw_dx")
            show_TZero = c_f.checkbox("Show T-Zero", value=bool(sf["show_TZero"]), key="qtw_tz")
            c_g, c_h = st.columns(2)
            show_bo_col = c_g.checkbox("Show BO", value=bool(sf["show_bo_col"]), key="qtw_bo")
            time_rows_filled = c_h.checkbox(
                "Fill Time Bg",
                value=bool(sf["time_rows_filled"]),
                help="ON = Color all rows in DX-Trend / T-Zero / BO columns; OFF = Only rows with visible timestamp.",
                key="qtw_fill",
            )

            hc_chart_mode = st.checkbox(
                "Chart Hover Mode",
                value=bool(sf.get("hc_chart_mode", True)),
                help="ON = TradingView-style candlestick chart hover on Symbol. OFF = compact Metric hover card.",
                key="qtw_hc_mode",
            )
        else:
            # HawkEye: show ONLY controls that actively apply to HawkEye; preserve all hidden settings untouched
            hc1, hc2 = st.columns(2)
            scan_tf = hc1.selectbox(
                "Scan TF",
                options=SCAN_TF_OPTIONS,
                index=SCAN_TF_OPTIONS.index(sf["scan_tf"]) if sf["scan_tf"] in SCAN_TF_OPTIONS else SCAN_TF_OPTIONS.index("5"),
                key="qtw_he_tf",
            )
            htf_tf = hc2.selectbox(
                "HTF",
                options=HTF_OPTIONS,
                index=HTF_OPTIONS.index(sf["htf_tf"]) if sf["htf_tf"] in HTF_OPTIONS else HTF_OPTIONS.index("15"),
                help="Higher Timeframe shown in Mini Table Overlay (in-RAM resampled for 15/30/60).",
                key="qtw_he_htf",
            )
            _he_sort_opts = ["Percentage", "Alphabetical", "Price"]
            _cur_he_sort = str(sf.get("sort_by", "Percentage"))
            sort_by = st.selectbox(
                "Sort By",
                options=_he_sort_opts,
                index=_he_sort_opts.index(_cur_he_sort) if _cur_he_sort in _he_sort_opts else 0,
                key="qtw_he_sort",
            )
            preload_htf = bool(sf.get("preload_htf", False))
            bo_period = sf.get("bo_period", "PD")
            bo_candle_size = float(sf.get("bo_candle_size", 0.25))
            cr_back_days = int(sf.get("cr_back_days", 0))
            st_cr_back_days = int(sf.get("st_cr_back_days", 0))
            dx_both_st_cross = bool(sf.get("dx_both_st_cross", True))
            use_st_flt = bool(sf.get("use_st_flt", False))
            hl_st_cr = bool(sf.get("hl_st_cr", False))
            use_rsi_flt = bool(sf.get("use_rsi_flt", False))
            rsi_min = float(sf.get("rsi_min", 60.0))
            rsi_max = float(sf.get("rsi_max", 70.0))
            use_time_flt = bool(sf.get("use_time_flt", False))
            time_start = int(sf.get("time_start", 1430))
            time_end = int(sf.get("time_end", 1530))
            show_stock_tb = bool(sf.get("show_stock_tb", True))
            show_idx_tb = bool(sf.get("show_idx_tb", False))
            show_vt = False
            show_ltp = bool(sf.get("show_ltp", True))
            show_pct_col = bool(sf.get("show_pct_col", True))
            show_rsi_col = bool(sf.get("show_rsi_col", True))
            show_obv_col = bool(sf.get("show_obv_col", True))
            show_st_diff_col = bool(sf.get("show_st_diff_col", True))
            st_diff_mult = str(sf.get("st_diff_mult", "3"))
            show_st_cr_col = bool(sf.get("show_st_cr_col", True))
            show_TZero = bool(sf.get("show_TZero", True))
            show_bo_col = bool(sf.get("show_bo_col", True))
            time_rows_filled = bool(sf.get("time_rows_filled", False))
            hc_chart_mode = bool(sf.get("hc_chart_mode", True))
            st.markdown("---")

        with st.expander("Hover Chart Settings", expanded=False):
            if not is_he:
                hc_double_chart = st.checkbox(
                    "Double Chart (Scan TF | HTF)",
                    value=bool(sf.get("hc_double_chart", False)),
                    help="Show Scan TF and HTF charts side by side on Symbol hover. (15/30/60 resample instantly in RAM; D uses Preload HTF.)",
                    key="qtw_hc_double",
                )
            else:
                hc_double_chart = bool(sf.get("hc_double_chart", False))
            hcc1, hcc2 = st.columns(2)
            hc_show_cloud = hcc1.checkbox("ST Fill Cloud", value=bool(sf.get("hc_show_cloud", False)), key="qtw_hc_cloud")
            hc_show_mini_tbl = hcc2.checkbox("Mini Table", value=bool(sf.get("hc_show_mini_tbl", False)), key="qtw_hc_mini")
            hcc3, hcc4 = st.columns(2)
            hc_show_rsi = hcc3.checkbox("Show RSI (21)", value=bool(sf.get("hc_show_rsi", True)), key="qtw_hc_rsi")
            hc_show_obv = hcc4.checkbox("Show OBV (50)", value=bool(sf.get("hc_show_obv", True)), key="qtw_hc_obv")
            hcc5, hcc6 = st.columns(2)
            hc_show_rs = hcc5.checkbox("Show RS", value=bool(sf.get("hc_show_rs", True)), key="qtw_hc_rs")
            hc_show_price_line = hcc6.checkbox("Price Line", value=bool(sf.get("hc_show_price_line", True)), key="qtw_hc_pline")
            hc_bars = st.slider("Candles Shown", min_value=25, max_value=120, value=int(sf.get("hc_bars", 65)), step=5, key="qtw_hc_bars")
            hc_width = st.slider("Chart Width (px)", min_value=220, max_value=820, value=int(sf.get("hc_width", 440)), step=20, key="qtw_hc_width")

        st.caption("Scrip Columns", help="Independent per tab (Options / Spot / HawkEye). TV: Tradingview Scrip · TP: Trade Point Scrip · Broker: Broker Scrip")
        seg_p = active_segment if active_segment in ("fo", "eq", "he") else "fo"
        _seg_def_tv = seg_p in ("fo", "eq")
        _seg_def_tp = seg_p in ("fo", "eq")
        chk_tv = st.checkbox("TV", value=bool(sf.get(f"{seg_p}_chk_tv", _seg_def_tv)), key=f"qtw_{seg_p}_tv")
        chk_tp = st.checkbox("TP", value=bool(sf.get(f"{seg_p}_chk_tp", _seg_def_tp)), key=f"qtw_{seg_p}_tp")
        chk_broker = st.checkbox("Broker", value=bool(sf.get(f"{seg_p}_chk_broker", False)), key=f"qtw_{seg_p}_broker")

        _fo_tv = chk_tv if seg_p == "fo" else bool(sf.get("fo_chk_tv", True))
        _fo_tp = chk_tp if seg_p == "fo" else bool(sf.get("fo_chk_tp", True))
        _fo_brk = chk_broker if seg_p == "fo" else bool(sf.get("fo_chk_broker", False))
        _eq_tv = chk_tv if seg_p == "eq" else bool(sf.get("eq_chk_tv", True))
        _eq_tp = chk_tp if seg_p == "eq" else bool(sf.get("eq_chk_tp", True))
        _eq_brk = chk_broker if seg_p == "eq" else bool(sf.get("eq_chk_broker", False))
        _he_tv = chk_tv if seg_p == "he" else bool(sf.get("he_chk_tv", False))
        _he_tp = chk_tp if seg_p == "he" else bool(sf.get("he_chk_tp", False))
        _he_brk = chk_broker if seg_p == "he" else bool(sf.get("he_chk_broker", False))

        st.session_state["qt_filters"] = {
            "search": search,
            "scan_tf": scan_tf,
            "htf_tf": htf_tf,
            "use_stock_group": use_stock_group,
            "group_sel": group_sel,
            "sort_by": sort_by,
            "bo_period": bo_period,
            "bo_candle_size": float(bo_candle_size),
            "cr_back_days": int(cr_back_days),
            "st_cr_back_days": int(st_cr_back_days),
            "dx_both_st_cross": dx_both_st_cross,
            "hl_st_cr": hl_st_cr,
            "use_st_flt": use_st_flt,
            "use_rsi_flt": use_rsi_flt,
            "rsi_min": float(rsi_min),
            "rsi_max": float(rsi_max),
            "use_time_flt": use_time_flt,
            "time_start": int(time_start),
            "time_end": int(time_end),
            "use_ltp_flt": use_ltp_flt,
            "ltp_flt_val": float(ltp_flt_val),
            "show_vt": show_vt,
            "preload_htf": preload_htf,
            "show_stock_tb": show_stock_tb,
            "show_idx_tb": show_idx_tb,
            "show_ltp": show_ltp,
            "show_pct_col": show_pct_col,
            "show_rsi_col": show_rsi_col,
            "show_obv_col": show_obv_col,
            "show_st_diff_col": show_st_diff_col,
            "st_diff_mult": st_diff_mult,
            "show_st_cr_col": show_st_cr_col,
            "show_TZero": show_TZero,
            "show_bo_col": show_bo_col,
            "time_rows_filled": time_rows_filled,
            "hc_chart_mode": hc_chart_mode,
            "hc_double_chart": hc_double_chart,
            "hc_show_cloud": hc_show_cloud,
            "hc_show_mini_tbl": hc_show_mini_tbl,
            "hc_show_rsi": hc_show_rsi,
            "hc_show_obv": hc_show_obv,
            "hc_show_rs": hc_show_rs,
            "hc_show_price_line": hc_show_price_line,
            "hc_bars": int(hc_bars),
            "hc_width": int(hc_width),
            "layout": layout_view,
            "min_strike": min_strike,
            "max_lot": max_lot,
            "chk_tv": chk_tv,
            "chk_tp": chk_tp,
            "chk_broker": chk_broker,
            "fo_chk_tv": _fo_tv,
            "fo_chk_tp": _fo_tp,
            "fo_chk_broker": _fo_brk,
            "eq_chk_tv": _eq_tv,
            "eq_chk_tp": _eq_tp,
            "eq_chk_broker": _eq_brk,
            "he_chk_tv": _he_tv,
            "he_chk_tp": _he_tp,
            "he_chk_broker": _he_brk,
        }

    st.html(
        '<input type="checkbox" id="qf-filter-toggle-cb" '
        'style="position:fixed;opacity:0;pointer-events:none;width:0;height:0;" />'
        '<label for="qf-filter-toggle-cb" class="qf-sidebar-arrow-btn qf-filter-expand-btn" '
        'title="Open Filters sidebar"><span class="qf-material-icon">'
        'keyboard_double_arrow_left</span></label>'
    )
    return st.session_state["qt_filters"]


# =====================================================================
# TABLE STYLING, VALUE TABLE & KPIs
# =====================================================================
def _build_display_frame(df_raw: pd.DataFrame, sf: Dict[str, Any], include_fo_cols: bool = False):
    if df_raw.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    df = df_raw[df_raw["HasData"] == True].copy()  # noqa: E712
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    if sf["search"].strip():
        q = sf["search"].strip().lower()
        df = df[df["Symbol"].astype(str).str.lower().str.contains(q, regex=False)]
    if sf["use_ltp_flt"]:
        df = df[df["LTP"] > float(sf["ltp_flt_val"])]
    if sf["use_st_flt"]:
        df = df[df["st_state"] != 0]
    if sf["use_time_flt"]:
        t_start = int(sf["time_start"])
        t_end = int(sf["time_end"])
        def _in_range(ms: int) -> bool:
            if not ms or ms <= 0:
                return False
            dt = datetime.fromtimestamp(ms / 1000.0, tz=get_ist_now().tzinfo)
            hhmm = dt.hour * 100 + dt.minute
            return t_start <= hhmm <= t_end
        df = df[df["tzero_time_ms"].apply(_in_range)]

    if include_fo_cols:
        ms_raw = str(sf.get("min_strike", "")).strip()
        if ms_raw and "StrikePrice" in df.columns:
            try:
                df = df[df["StrikePrice"] >= float(ms_raw)]
            except ValueError:
                pass
        ml_raw = str(sf.get("max_lot", "")).strip()
        if ml_raw and "Lot Size" in df.columns:
            try:
                df = df[df["Lot Size"] <= float(ml_raw)]
            except ValueError:
                pass

    st_diff_mult = str(sf.get("st_diff_mult", "3"))
    st_diff_src = "st1_diff_pct" if st_diff_mult == "1" else "st3_diff_pct"
    st_diff_col = f"Diff ST({st_diff_mult})"

    df = sort_scanner_df(df, sf["sort_by"], st_diff_mult=st_diff_mult)
    df.index = range(1, len(df) + 1)
    df.index.name = "Sr."

    dx_col = f"DX-Trend ({sf['st_cr_back_days']})" if sf["st_cr_back_days"] > 0 else "DX-Trend"
    tz_col = f"T-Zero ({sf['cr_back_days']})" if sf["cr_back_days"] > 0 else "T-Zero"
    bo_col = f"BO: {sf['bo_period']}"

    disp = pd.DataFrame(index=df.index)
    disp["Symbol"] = df["Symbol"]
    if include_fo_cols:
        for col in ("StrikePrice", "Lot Size"):
            if col in df.columns:
                disp[col] = df[col]
    if sf["show_ltp"]:
        disp["LTP"] = df["LTP"]
    if sf["show_pct_col"]:
        disp["% CHG"] = df["% CHG"]
    if sf["show_rsi_col"]:
        disp["RSI"] = df["RSI"]
    if sf["show_obv_col"]:
        disp["OBV"] = df["OBV"]
    if sf.get("show_st_diff_col", True):
        disp[st_diff_col] = df[st_diff_src] if st_diff_src in df.columns else np.nan
    if sf["show_st_cr_col"]:
        disp[dx_col] = df["DX-Trend"]
    if sf["show_TZero"]:
        disp[tz_col] = df["T-Zero"]
    if sf["show_bo_col"]:
        disp[bo_col] = df["BO"]

    if sf["chk_tv"] and "Tradingview Scrip" in df.columns:
        disp["Tradingview Scrip"] = df["Tradingview Scrip"]
    if sf["chk_tp"] and "Trade Point Scrip" in df.columns:
        disp["Trade Point Scrip"] = df["Trade Point Scrip"]
    if sf["chk_broker"] and "Broker Scrip" in df.columns:
        disp["Broker Scrip"] = df["Broker Scrip"]

    col_map = {"dx_col": dx_col, "tz_col": tz_col, "bo_col": bo_col, "st_diff_col": st_diff_col, "st_diff_src": st_diff_src}
    return disp, df, col_map


def _render_styled_table(
    title: str,
    df_raw: pd.DataFrame,
    sf: Dict[str, Any],
    key_prefix: str,
    include_fo_cols: bool = False,
    popup_ctx: Optional[Dict[str, Any]] = None,
) -> None:
    disp, meta_df, col_map = _build_display_frame(df_raw, sf, include_fo_cols=include_fo_cols)
    ts = get_ist_now().strftime("%Y-%m-%d_%H-%M-%S")
    fname = f"{key_prefix}_{ts}.csv"
    csv_bytes = disp.to_csv(index=True).encode("utf-8") if not disp.empty else b""

    if key_prefix == "qt_fo_ce":
        hdr_cls, pill_cls = "qf-section-hdr qf-section-hdr-ce", "qf-count-pill qf-count-pill-ce"
    elif key_prefix == "qt_fo_pe":
        hdr_cls, pill_cls = "qf-section-hdr qf-section-hdr-pe", "qf-count-pill qf-count-pill-pe"
    else:
        hdr_cls, pill_cls = "qf-section-hdr qf-section-hdr-spot", "qf-count-pill qf-count-pill-spot"

    with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"hdr_row_{key_prefix}"):
        st.markdown(
            f'<div class="{hdr_cls}"><span>{title}</span>'
            f'<span class="{pill_cls}">{len(disp)} rows</span></div>',
            unsafe_allow_html=True,
            width="stretch",
        )
        st.download_button(
            "📥 CSV",
            data=csv_bytes,
            file_name=fname,
            mime="text/csv",
            key=f"dl_{key_prefix}",
            disabled=disp.empty,
            help=f"Download as {fname}",
        )

    if disp.empty:
        st.info("No matching symbols for the current filters.")
        return

    def _style_fn(data: pd.DataFrame) -> pd.DataFrame:
        t = THEME
        n = len(data)
        cols = list(data.columns)
        styles = pd.DataFrame("", index=data.index, columns=cols)
        fill_all = bool(sf["time_rows_filled"])

        now_ist = get_ist_now()
        hm_now = (now_ist.hour, now_ist.minute)
        is_live_hm = now_ist.weekday() < 5 and (9, 15) <= hm_now <= (15, 30)
        _win_map = {"2": 6.0, "3": 9.0, "5": 15.0, "10": 20.0, "15": 30.0}
        window_min = _win_map.get(str(sf["scan_tf"]), 30.0)
        now_ms = int(now_ist.timestamp() * 1000)

        def _calc_recent_mask(flag_key: str, ms_key: str) -> np.ndarray:
            if is_live_hm and ms_key in meta_df.columns and str(sf["scan_tf"]) in _win_map:
                ts_arr = meta_df[ms_key].to_numpy(dtype=np.int64)
                elapsed = (now_ms - ts_arr) / 60000.0
                return (ts_arr > 0) & (elapsed >= 0.0) & (elapsed <= window_min)
            return meta_df[flag_key].to_numpy(dtype=bool)

        is_dx_rec = _calc_recent_mask("dx_recent", "dx_time_ms")
        is_tz_rec = _calc_recent_mask("tzero_recent", "tzero_time_ms")
        is_rec = is_dx_rec if sf["hl_st_cr"] else is_tz_rec
        if np.any(is_rec):
            styles["Symbol"] = np.where(is_rec, f"background-color: {t['yellow_bg']};", "")

        if "% CHG" in cols:
            pct_vals = meta_df["% CHG"].to_numpy(dtype=float)
            pct_bg = np.where(
                pct_vals > 0, f"background-color: {t['green_bg']};",
                np.where(pct_vals < 0, f"background-color: {t['red_bg']};", ""),
            )
            styles["% CHG"] = pct_bg

        if "RSI" in cols:
            rv = meta_df["RSI"].to_numpy(dtype=float)
            valid_r = ~np.isnan(rv)
            r_min, r_max = float(sf["rsi_min"]), float(sf["rsi_max"])
            if sf["use_rsi_flt"]:
                in_rng = valid_r & (rv >= r_min) & (rv <= r_max)
                styles["RSI"] = np.where(
                    ~valid_r, "",
                    np.where(
                        in_rng, f"background-color: {t['purple_bg']};",
                        np.where(rv > 50.0, f"background-color: {t['green_bg']};", f"background-color: {t['red_bg']};"),
                    ),
                )
            else:
                styles["RSI"] = np.where(
                    ~valid_r, "",
                    np.where(rv > 50.0, f"background-color: {t['green_bg']};", f"background-color: {t['red_bg']};"),
                )

        if "OBV" in cols:
            has_v = meta_df["has_vol"].to_numpy(dtype=bool)
            obv_f = meta_df["obv_flag"].to_numpy(dtype=float)
            styles["OBV"] = np.where(
                ~has_v, "",
                np.where(obv_f > 0, f"background-color: {t['green_bg']};", f"background-color: {t['red_bg']};"),
            )

        diff_cname = col_map.get("st_diff_col", "")
        if diff_cname in cols:
            dv = data[diff_cname].to_numpy(dtype=float)
            valid_d = ~np.isnan(dv)
            styles[diff_cname] = np.where(
                ~valid_d, "",
                np.where(
                    dv > 0, f"background-color: {t['green_bg']};",
                    np.where(dv < 0, f"background-color: {t['red_bg']};", ""),
                ),
            )

        for cname, dkey, rec_mask in (
            (col_map["dx_col"], "dx_dir", is_dx_rec if sf["hl_st_cr"] else None),
            (col_map["tz_col"], "sig", None if sf["hl_st_cr"] else is_tz_rec),
            (col_map["bo_col"], "bo_dir", None),
        ):
            if cname in cols:
                txt_nonempty = data[cname].astype(str).to_numpy() != ""
                dir_arr = meta_df[dkey].to_numpy(dtype=int)
                show_mask = fill_all | txt_nonempty
                base_bg = np.where(
                    ~show_mask, "",
                    np.where(
                        dir_arr == 1, f"background-color: {t['green_bg']};",
                        np.where(dir_arr == -1, f"background-color: {t['red_bg']};", f"background-color: {t['gray_bg']};"),
                    ),
                )
                if rec_mask is not None:
                    styles[cname] = np.where(rec_mask, f"background-color: {t['yellow_bg']};", base_bg)
                else:
                    styles[cname] = base_bg
        return styles

    def _esc(val: Any) -> str:
        return html_lib.escape("" if val is None else str(val))

    def _can_resample_htf(scan_tf: str, htf: str) -> bool:
        """True when HTF (15/30/60) can be cleanly resampled from already-loaded scan_tf candles in RAM."""
        if scan_tf == "D" or htf == "D":
            return False
        s_m, h_m = int(scan_tf), int(htf)
        return h_m >= s_m and (h_m % s_m == 0)

    htf_lbl = str(sf.get("htf_tf", "15"))
    scan_lbl = str(sf.get("scan_tf", "5"))
    can_resample = _can_resample_htf(scan_lbl, htf_lbl)
    htf_cache = st.session_state.setdefault("_vt_htf_cache", {})
    m_cache = st.session_state.setdefault("_vt_htf_metrics_cache", {})
    meta_records = meta_df.to_dict("records")

    # Resolve benchmark HTF DataFrame ONCE per table (not per row!)
    df_b_htf_global: Optional[pd.DataFrame] = None
    b_sig_global = (0, 0.0)
    if popup_ctx is not None:
        api_p = popup_ctx["api_provider"]
        k_field = _key_field(api_p)
        bench_inst = popup_ctx.get("bench_inst")
        df_b_scan = popup_ctx.get("df_bench_scan")
        if can_resample and df_b_scan is not None and not df_b_scan.empty:
            if htf_lbl == scan_lbl:
                df_b_htf_global = df_b_scan
            else:
                b_ts = int(df_b_scan["timestamp"].iloc[-1].timestamp())
                b_cl = round(float(df_b_scan["close"].iloc[-1]), 2)
                br_key = ("__bench_res__", api_p, scan_lbl, htf_lbl, len(df_b_scan), b_ts, b_cl)
                if br_key not in htf_cache:
                    htf_cache[br_key] = fast_resample_ohlcv(df_b_scan, htf_lbl)
                df_b_htf_global = htf_cache[br_key]
        elif bench_inst:
            b_k = str(bench_inst.get(k_field, "") or "")
            if b_k:
                bk_key = (b_k, api_p, htf_lbl)
                if bk_key in htf_cache:
                    df_b_htf_global = htf_cache[bk_key]
                else:
                    disk_b = load_disk_candle_if_exists(api_p, htf_lbl, b_k)
                    if disk_b is not None:
                        htf_cache[bk_key] = disk_b
                        df_b_htf_global = disk_b
                    elif sf.get("preload_htf", False) and popup_ctx.get("access_token"):
                        df_b_htf_global = _fetch_single_htf_cached(bench_inst, api_p, popup_ctx["access_token"], htf_lbl)
        if df_b_htf_global is not None and not df_b_htf_global.empty:
            b_sig_global = (
                int(df_b_htf_global["timestamp"].iloc[-1].timestamp()),
                round(float(df_b_htf_global["close"].iloc[-1]), 2),
            )
            bench_ts_ns_global = _ts_to_epoch_ns(df_b_htf_global["timestamp"])
            bench_close_global = df_b_htf_global["close"].to_numpy(dtype=float)
        else:
            bench_ts_ns_global = None
            bench_close_global = None
    else:
        bench_ts_ns_global = None
        bench_close_global = None

    # Only hit network for HTF when it CANNOT be resampled from already-loaded scan_tf candles (e.g. D or htf < scan_tf)
    if (
        popup_ctx is not None
        and not can_resample
        and sf.get("preload_htf", False)
        and popup_ctx.get("access_token")
        and meta_records
    ):
        api_p = popup_ctx["api_provider"]
        tok = popup_ctx["access_token"]
        k_field = _key_field(api_p)
        missing_htf_insts: List[Dict[str, str]] = []
        seen_k = set()
        for m_rec in meta_records:
            ik = str(m_rec.get(k_field, "") or "")
            if not ik or ik in seen_k:
                continue
            seen_k.add(ik)
            c_key = (ik, api_p, htf_lbl)
            if c_key in htf_cache:
                continue
            disk_df = load_disk_candle_if_exists(api_p, htf_lbl, ik)
            if disk_df is not None and not disk_df.empty:
                htf_cache[c_key] = disk_df
                continue
            missing_htf_insts.append({
                "symbol": ik,
                "upstox_key": str(m_rec.get("upstox_key", "")),
                "definedge_key": str(m_rec.get("definedge_key", "")),
                "aliceblue_key": str(m_rec.get("aliceblue_key", "")),
            })
        if missing_htf_insts:
            prog_h = st.progress(0.0, text=f"Preloading HTF ({htf_lbl}) candles 0/{len(missing_htf_insts)}...")
            chunk_sz = 20
            for start_i in range(0, len(missing_htf_insts), chunk_sz):
                batch = missing_htf_insts[start_i : start_i + chunk_sz]
                fetched_h = fetch_candles_batch(batch, tok, provider=api_p, scan_tf=htf_lbl)
                for inst in batch:
                    fk = inst["symbol"]
                    htf_cache[(fk, api_p, htf_lbl)] = fetched_h.get(fk)
                done_h = min(start_i + chunk_sz, len(missing_htf_insts))
                prog_h.progress(done_h / len(missing_htf_insts), text=f"Preloading HTF ({htf_lbl}) candles {done_h}/{len(missing_htf_insts)}...")
            prog_h.empty()

    def _get_htf_info_fast(m_rec: Dict[str, Any]) -> Dict[str, Any]:
        if popup_ctx is None:
            return {"ok": False}
        api_p = popup_ctx["api_provider"]
        k_field = _key_field(api_p)
        inst_key = str(m_rec.get(k_field, "") or "")
        if not inst_key:
            return {"ok": False}

        # Fast path 1: instant in-RAM resample from already-loaded scan_tf candles (0 network calls!)
        if can_resample:
            c_map = popup_ctx.get("candle_map") or {}
            ck = str(m_rec.get("candle_key", m_rec.get("Symbol", "")))
            df_src = c_map.get(ck)
            if df_src is None or df_src.empty:
                return {"ok": False}
            s_len = len(df_src)
            s_ts = int(df_src["timestamp"].iloc[-1].timestamp())
            s_cl = round(float(df_src["close"].iloc[-1]), 2)
            m_sig = ("res_m", inst_key, api_p, scan_lbl, htf_lbl, s_len, s_ts, s_cl, b_sig_global)
            cached_m = m_cache.get(m_sig)
            if cached_m is not None:
                return cached_m
            df_htf = df_src if htf_lbl == scan_lbl else fast_resample_ohlcv(df_src, htf_lbl)
            res_m = compute_vt_metrics_fast(df_htf, bench_ts_ns_global, bench_close_global)
            m_cache[m_sig] = res_m
            return res_m

        # Fast path 2: memory / disk cache (negative lookups cached as None so disk isn't re-hit)
        c_key = (inst_key, api_p, htf_lbl)
        if c_key in htf_cache:
            df_htf = htf_cache[c_key]
        else:
            df_htf = load_disk_candle_if_exists(api_p, htf_lbl, inst_key)
            htf_cache[c_key] = df_htf
        if df_htf is None or df_htf.empty:
            return {"ok": False}
        m_sig = (
            "htf_m", inst_key, api_p, htf_lbl, len(df_htf),
            int(df_htf["timestamp"].iloc[-1].timestamp()),
            round(float(df_htf["close"].iloc[-1]), 2),
            b_sig_global,
        )
        cached_m = m_cache.get(m_sig)
        if cached_m is not None:
            return cached_m
        res_m = compute_vt_metrics_fast(df_htf, bench_ts_ns_global, bench_close_global)
        m_cache[m_sig] = res_m
        return res_m

    if len(m_cache) > 3000:
        m_cache.clear()

    styles_df = _style_fn(disp)
    t = THEME
    cols = list(disp.columns)
    disp_records = disp.to_dict("records")
    style_records = styles_df.to_dict("records")
    sr_indices = list(disp.index)
    st_diff_col_name = col_map.get("st_diff_col", "Diff ST(3)")
    num_cols = {"LTP", "% CHG", "RSI", "StrikePrice", "Lot Size", st_diff_col_name}

    def _fmt_cell(col: str, val: Any) -> str:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return "—"
        if col == "LTP" or col == "RSI" or col == "StrikePrice":
            return f"{float(val):.2f}"
        if col == "% CHG" or col == st_diff_col_name:
            return f"{float(val):+.2f}%"
        if col == "Lot Size":
            return f"{int(val)}"
        return str(val)

    def _sort_val(col: str, val: Any) -> Any:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return ""
        if col in num_cols:
            return float(val)
        return str(val)

    thead_cells = ['<th data-col="0" data-type="num">Sr.</th>']
    for ci, col in enumerate(cols, start=1):
        dtype = "num" if col in num_cols else "str"
        align_cls = " col-sym" if col == "Symbol" else ""
        thead_cells.append(f'<th data-col="{ci}" data-type="{dtype}" class="{align_cls}">{_esc(col)}</th>')

    green_bg, red_bg, gray_bg = t["green_bg"], t["red_bg"], t["gray_bg"]
    kpi_g, kpi_r = t["kpi_green"], t["kpi_red"]
    hc_mode = bool(sf.get("hc_chart_mode", True))
    hc_double = bool(sf.get("hc_double_chart", False))
    hc_bars = int(sf.get("hc_bars", 65))
    hc_cache = st.session_state.setdefault("_hc_cache", {})
    if len(hc_cache) > 2500:
        hc_cache.clear()
    scan_b_ts_ns: Optional[np.ndarray] = None
    scan_b_close: Optional[np.ndarray] = None
    scan_b_sig = (0, 0.0)
    if hc_mode and popup_ctx is not None:
        df_bs = popup_ctx.get("df_bench_scan")
        if df_bs is not None and not df_bs.empty:
            scan_b_sig = (
                int(df_bs["timestamp"].iloc[-1].timestamp()),
                round(float(df_bs["close"].iloc[-1]), 2),
            )
            scan_b_ts_ns = _ts_to_epoch_ns(df_bs["timestamp"])
            scan_b_close = df_bs["close"].to_numpy(dtype=float)

    def _get_hc_pair(m_rec: Dict[str, Any], live_p: Optional[float]):
        if not hc_mode or popup_ctx is None:
            return None, None
        c_map = popup_ctx.get("candle_map") or {}
        ck = str(m_rec.get("candle_key", m_rec.get("Symbol", "")))
        api_p = popup_ctx["api_provider"]
        k_field = _key_field(api_p)
        inst_key = str(m_rec.get(k_field, "") or "")
        lp_r = round(float(live_p), 2) if (live_p is not None and live_p > 0) else 0.0

        c_scan = None
        df_src = c_map.get(ck)
        if df_src is not None and not df_src.empty:
            s_len = len(df_src)
            s_ts = int(df_src["timestamp"].iloc[-1].timestamp())
            s_cl = round(float(df_src["close"].iloc[-1]), 2)
            sc_key = ("sc", ck, scan_lbl, s_len, s_ts, s_cl, lp_r, scan_b_sig, hc_bars)
            if sc_key in hc_cache:
                c_scan = hc_cache[sc_key]
            else:
                c_scan = build_hover_chart_data(df_src, scan_b_ts_ns, scan_b_close, tf_label=scan_lbl, max_bars=hc_bars, live_ltp=live_p)
                hc_cache[sc_key] = c_scan

        c_htf = None
        if hc_double:
            if htf_lbl == scan_lbl:
                c_htf = c_scan
            elif can_resample and df_src is not None and not df_src.empty:
                s_len = len(df_src)
                s_ts = int(df_src["timestamp"].iloc[-1].timestamp())
                s_cl = round(float(df_src["close"].iloc[-1]), 2)
                hr_key = ("hr", ck, scan_lbl, htf_lbl, s_len, s_ts, s_cl, lp_r, b_sig_global, hc_bars)
                if hr_key in hc_cache:
                    c_htf = hc_cache[hr_key]
                else:
                    df_htf_c = fast_resample_ohlcv(df_src, htf_lbl)
                    c_htf = build_hover_chart_data(df_htf_c, bench_ts_ns_global, bench_close_global, tf_label=htf_lbl, max_bars=hc_bars, live_ltp=live_p)
                    hc_cache[hr_key] = c_htf
            elif inst_key:
                ck_htf = (inst_key, api_p, htf_lbl)
                df_htf_c = htf_cache.get(ck_htf)
                if df_htf_c is None and ck_htf not in htf_cache:
                    df_htf_c = load_disk_candle_if_exists(api_p, htf_lbl, inst_key)
                    htf_cache[ck_htf] = df_htf_c
                if df_htf_c is not None and not df_htf_c.empty:
                    h_len = len(df_htf_c)
                    h_ts = int(df_htf_c["timestamp"].iloc[-1].timestamp())
                    h_cl = round(float(df_htf_c["close"].iloc[-1]), 2)
                    hk_key = ("hd", inst_key, api_p, htf_lbl, h_len, h_ts, h_cl, lp_r, b_sig_global, hc_bars)
                    if hk_key in hc_cache:
                        c_htf = hc_cache[hk_key]
                    else:
                        c_htf = build_hover_chart_data(df_htf_c, bench_ts_ns_global, bench_close_global, tf_label=htf_lbl, max_bars=hc_bars, live_ltp=live_p)
                        hc_cache[hk_key] = c_htf

        return c_scan, c_htf

    hover_payload: Dict[str, Dict[str, Any]] = {}
    charts_payload: Dict[str, Dict[str, Any]] = {}
    body_rows: List[str] = []

    for r_i, (sr_idx, row_vals, m_row, st_row) in enumerate(zip(sr_indices, disp_records, meta_records, style_records)):
        row_id = str(r_i)

        has_c = bool(m_row.get("has_candles", False))
        opt_t = m_row.get("OptionType") or ""
        strike_v = m_row.get("StrikePrice")
        disp_name = (
            f"{m_row.get('Symbol', '')} {float(strike_v):g} {opt_t}"
            if (opt_t and strike_v is not None and not (isinstance(strike_v, float) and np.isnan(strike_v)))
            else str(m_row.get("Symbol", ""))
        )
        ltp_v = m_row.get("LTP", np.nan)
        pct_v = m_row.get("% CHG", np.nan)
        ltp_ok = ltp_v is not None and not (isinstance(ltp_v, float) and np.isnan(ltp_v))
        pct_ok = pct_v is not None and not (isinstance(pct_v, float) and np.isnan(pct_v))
        ltp_str = f"₹{float(ltp_v):.2f}" if ltp_ok else "—"
        pct_str = f"{float(pct_v):+.2f}%" if pct_ok else "—"
        pct_col = kpi_g if (pct_ok and float(pct_v) >= 0) else kpi_r

        ch_ok = has_c
        ch_st_t = str(m_row.get("vt_st_text", "Bull" if int(m_row.get("st_slow_dir", 0)) == -1 else "Bear")) if ch_ok else "—"
        ch_st_s = int(m_row.get("vt_st_state", m_row.get("st_state", 0))) if ch_ok else 0
        ch_rsi_t = str(m_row.get("vt_rsi_text", "—")) if ch_ok else "—"
        ch_rsi_b = bool(m_row.get("vt_rsi_bull", False)) if ch_ok else False
        ch_obv_t = str(m_row.get("vt_obv_text", "—")) if ch_ok else "—"
        ch_obv_b = bool(m_row.get("vt_obv_bull", True)) if ch_ok else False
        ch_rs_t = str(m_row.get("vt_rs_text", "—")) if ch_ok else "—"
        ch_rs_b = bool(m_row.get("rs_bull", False)) if ch_ok else False

        diff_src_key = col_map.get("st_diff_src", "st3_diff_pct")
        diff_lbl_txt = col_map.get("st_diff_col", "Diff ST(3)")
        ch_diff_v = m_row.get(diff_src_key, np.nan) if ch_ok else np.nan
        ch_diff_ok = ch_ok and ch_diff_v is not None and not (isinstance(ch_diff_v, float) and np.isnan(ch_diff_v))
        ch_diff_t = f"{float(ch_diff_v):+.2f}%" if ch_diff_ok else "—"
        ch_diff_bg = (green_bg if float(ch_diff_v) > 0 else (red_bg if float(ch_diff_v) < 0 else gray_bg)) if ch_diff_ok else gray_bg

        ht_info = _get_htf_info_fast(m_row)
        ht_ok = bool(ht_info.get("ok", False))
        ht_st_key = "st1_val" if diff_src_key == "st1_diff_pct" else "st3_val"
        ht_st_val = ht_info.get(ht_st_key, np.nan) if ht_ok else np.nan
        if ht_ok and ltp_ok and ht_st_val is not None and not (isinstance(ht_st_val, float) and np.isnan(ht_st_val)) and float(ht_st_val) != 0:
            ht_diff_v = round(((float(ltp_v) - float(ht_st_val)) / float(ht_st_val)) * 100.0, 2)
        else:
            ht_diff_v = ht_info.get(diff_src_key, np.nan) if ht_ok else np.nan
        ht_diff_ok = ht_ok and ht_diff_v is not None and not (isinstance(ht_diff_v, float) and np.isnan(ht_diff_v))
        ht_diff_t = f"{float(ht_diff_v):+.2f}%" if ht_diff_ok else "—"
        ht_diff_bg = (green_bg if float(ht_diff_v) > 0 else (red_bg if float(ht_diff_v) < 0 else gray_bg)) if ht_diff_ok else gray_bg

        hover_payload[row_id] = {
            "name": disp_name,
            "ltp": ltp_str,
            "pct": pct_str,
            "pctColor": pct_col,
            "chartOk": ch_ok,
            "htfOk": ht_ok,
            "diffLabel": diff_lbl_txt,
            "ch": {
                "st": ch_st_t, "stBg": (green_bg if ch_st_s == 1 else (red_bg if ch_st_s == -1 else gray_bg)) if ch_ok else gray_bg,
                "rsi": ch_rsi_t, "rsiBg": (green_bg if ch_rsi_b else red_bg) if ch_ok else gray_bg,
                "obv": ch_obv_t, "obvBg": (green_bg if ch_obv_b else red_bg) if ch_ok else gray_bg,
                "rs": ch_rs_t, "rsBg": (green_bg if ch_rs_b else red_bg) if ch_ok else gray_bg,
                "diff": ch_diff_t, "diffBg": ch_diff_bg,
            },
            "ht": {
                "st": str(ht_info.get("st_text", "—")) if ht_ok else "—",
                "stBg": (green_bg if ht_info.get("st_state") == 1 else (red_bg if ht_info.get("st_state") == -1 else gray_bg)) if ht_ok else gray_bg,
                "rsi": str(ht_info.get("rsi_text", "—")) if ht_ok else "—",
                "rsiBg": (green_bg if ht_info.get("rsi_bull") else red_bg) if ht_ok else gray_bg,
                "obv": str(ht_info.get("obv_text", "—")) if ht_ok else "—",
                "obvBg": (green_bg if ht_info.get("obv_bull") else red_bg) if ht_ok else gray_bg,
                "rs": str(ht_info.get("rs_text", "—")) if ht_ok else "—",
                "rsBg": (green_bg if ht_info.get("rs_bull") else red_bg) if ht_ok else gray_bg,
                "diff": ht_diff_t, "diffBg": ht_diff_bg,
            },
        }

        if hc_mode:
            c_scan_d, c_htf_d = _get_hc_pair(m_row, float(ltp_v) if ltp_ok else None)
            if c_scan_d is not None or c_htf_d is not None:
                entry_c: Dict[str, Any] = {"s": c_scan_d}
                if hc_double:
                    entry_c["h"] = c_htf_d
                charts_payload[row_id] = entry_c

        tds = [f'<td class="td-sr" data-val="{sr_idx}">{sr_idx}</td>']
        for col in cols:
            raw_v = row_vals[col]
            txt = _esc(_fmt_cell(col, raw_v))
            st_css = st_row[col]
            sv = _esc(_sort_val(col, raw_v))
            style_attr = f' style="{st_css}"' if st_css else ""
            if col == "Symbol":
                tds.append(
                    f'<td class="td-sym" data-val="{sv}" data-rid="{row_id}"{style_attr}>'
                    f'<span class="sym-hover">{txt}</span></td>'
                )
            elif col == "Tradingview Scrip":
                tv_clean = str(raw_v or "").strip().rstrip(",").strip()
                tv_attr = f' data-tv="{_esc(tv_clean)}"' if tv_clean else ""
                tds.append(
                    f'<td class="td-tv" data-val="{sv}"{tv_attr} '
                    f'title="Right-click for TradingView options"{style_attr}>{txt}</td>'
                )
            elif col in num_cols:
                tds.append(f'<td class="td-num" data-val="{sv}"{style_attr}>{txt}</td>')
            else:
                tds.append(f'<td data-val="{sv}"{style_attr}>{txt}</td>')
        body_rows.append("<tr>" + "".join(tds) + "</tr>")

    is_dark = (THEME_MODE == "dark")
    hdr_bg = "#1e293b" if is_dark else "#f8fafc"
    row_hover = "rgba(148,163,184,0.12)" if is_dark else "rgba(15,23,42,0.04)"
    popup_bg = "#0f172a" if is_dark else "#ffffff"
    popup_shadow = "0 14px 36px rgba(0,0,0,0.55)" if is_dark else "0 12px 32px rgba(15,23,42,0.18)"
    min_if_h = (555 if hc_double else 590) if (hc_mode and charts_payload) else 285
    tbl_max_h = min(760, max(240, 44 + len(disp) * 33))
    iframe_h = min(860, max(min_if_h, 52 + len(disp) * 33))
    payload_json = json.dumps(hover_payload, separators=(",", ":")).replace("</", "<\\/")
    charts_json = json.dumps(charts_payload, separators=(",", ":")).replace("</", "<\\/") if hc_mode else "{}"
    hc_cfg_json = json.dumps({
        "chartMode": hc_mode,
        "doubleChart": hc_double,
        "showCloud": bool(sf.get("hc_show_cloud", False)),
        "showMiniTbl": bool(sf.get("hc_show_mini_tbl", False)),
        "showRsi": bool(sf.get("hc_show_rsi", True)),
        "showObv": bool(sf.get("hc_show_obv", True)),
        "showRs": bool(sf.get("hc_show_rs", True)),
        "showPriceLine": bool(sf.get("hc_show_price_line", True)),
        "chartW": int(sf.get("hc_width", 440)),
        "dark": is_dark,
    })

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0;
    background: transparent;
    color: {t['text']};
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
  }}
  .wrap {{
    width: 100%;
    max-height: {tbl_max_h}px;
    overflow: auto;
    border: 1px solid {t['border']};
    border-radius: 10px;
    background: {t['surface']};
  }}
  table.qt {{
    width: 100%;
    border-collapse: collapse;
    table-layout: auto;
  }}
  table.qt thead th {{
    position: sticky;
    top: 0;
    z-index: 5;
    background: {hdr_bg};
    color: {t['text']};
    font-weight: 700;
    font-size: 12px;
    padding: 8px 10px;
    border-bottom: 1px solid {t['border']};
    border-right: 1px solid {t['border']};
    text-align: center;
    white-space: nowrap;
    cursor: pointer;
    user-select: none;
  }}
  table.qt thead th.col-sym {{ text-align: left; }}
  table.qt thead th:last-child, table.qt tbody td:last-child {{ border-right: none; }}
  table.qt tbody td {{
    padding: 5px 8px;
    border-bottom: 1px solid {t['border']};
    border-right: 1px solid {t['border']};
    text-align: center;
    font-weight: 600;
    font-size: 12.5px;
    white-space: nowrap;
    height: 31px;
    cursor: default;
    user-select: none;
    -webkit-user-select: none;
  }}
  table.qt tbody tr:last-child td {{ border-bottom: none; }}
  table.qt tbody tr:hover td {{ box-shadow: inset 0 0 0 9999px {row_hover}; }}
  table.qt tbody td.cell-sel {{
    box-shadow: inset 0 0 0 9999px {"rgba(56, 189, 248, 0.24)" if is_dark else "rgba(37, 99, 235, 0.16)"} !important;
  }}
  table.qt tbody td.cell-anchor {{
    outline: 2px solid {"#38bdf8" if is_dark else "#2563eb"};
    outline-offset: -2px;
  }}
  #copy-toast {{
    position: fixed;
    bottom: 12px;
    right: 14px;
    z-index: 10000;
    display: none;
    background: {"#0ea5e9" if is_dark else "#1d4ed8"};
    color: #ffffff;
    font-size: 11.5px;
    font-weight: 700;
    padding: 5px 10px;
    border-radius: 6px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.22);
    pointer-events: none;
  }}
  table.qt tbody td.td-sr {{ opacity: 0.6; font-size: 11.5px; width: 36px; font-variant-numeric: tabular-nums; }}
  table.qt tbody td.td-num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  table.qt tbody td.td-sym {{ text-align: left; cursor: pointer; }}
  .sym-hover {{
    border-bottom: 1px dotted rgba(100,116,139,0.55);
    padding-bottom: 1px;
  }}
  th.sort-asc::after {{ content: " ▲"; font-size: 10px; opacity: 0.7; }}
  th.sort-desc::after {{ content: " ▼"; font-size: 10px; opacity: 0.7; }}

  #tv-ctx-menu {{
    position: fixed;
    display: none;
    z-index: 10050;
    min-width: 196px;
    background: {popup_bg};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-radius: 8px;
    box-shadow: {popup_shadow};
    padding: 5px;
    font-size: 12px;
  }}
  #tv-ctx-menu .ctx-hdr {{
    padding: 4px 8px 6px;
    margin-bottom: 3px;
    border-bottom: 1px solid {t['border']};
    font-weight: 800;
    font-size: 11px;
    opacity: 0.8;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  #tv-ctx-menu a, #tv-ctx-menu button {{
    display: flex;
    align-items: center;
    gap: 7px;
    width: 100%;
    padding: 6px 8px;
    border: none;
    border-radius: 5px;
    background: transparent;
    color: {t['text']};
    text-decoration: none;
    font-family: inherit;
    font-size: 12px;
    font-weight: 600;
    text-align: left;
    cursor: pointer;
  }}
  #tv-ctx-menu a:hover, #tv-ctx-menu button:hover {{
    background: {"rgba(56,189,248,0.18)" if is_dark else "rgba(37,99,235,0.10)"};
  }}
  table.qt tbody td.td-tv {{ cursor: context-menu; }}
  #vt-popup {{
    position: fixed;
    display: none;
    z-index: 9999;
    width: 330px;
    max-width: calc(100vw - 16px);
    background: {popup_bg};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-radius: 10px;
    box-shadow: {popup_shadow};
    padding: 10px 12px;
    pointer-events: none;
  }}
  #vt-popup.hc-mode {{
    width: auto;
    padding: 4px;
    border-radius: 8px;
    background: {"#0f172a" if is_dark else "#ffffff"};
    border: 1px solid {"#334155" if is_dark else "#cbd5e1"};
    overflow: hidden;
  }}
  .hc-row {{
    display: flex;
    flex-direction: row;
    align-items: stretch;
    gap: 0;
  }}
  .hc-panel {{
    position: relative;
    line-height: 0;
  }}
  .hc-panel + .hc-panel {{
    border-left: 1px solid {"#334155" if is_dark else "#cbd5e1"};
  }}
  .hc-empty {{
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 18px;
    font-size: 12px;
    font-weight: 600;
    line-height: 1.45;
    color: {"#94a3b8" if is_dark else "#475569"};
  }}
  .hc-mini-wrap {{
    position: absolute;
    pointer-events: none;
    z-index: 3;
    background: {"rgba(15,23,42,0.72)" if is_dark else "rgba(255,255,255,0.65)"};
    border: 1px solid #ffffff;
    border-radius: 2px;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(0,0,0,0.14);
    line-height: 1.15;
  }}
  table.hc-mini {{
    border-collapse: collapse;
    font-size: 7.5px;
    color: {"#f1f5f9" if is_dark else "#000000"};
    white-space: nowrap;
  }}
  table.hc-mini th {{
    background: rgba(0, 0, 0, 0.70);
    color: #ffffff;
    font-weight: 700;
    padding: 1px 3.5px;
    border-right: 1px solid #ffffff;
    border-bottom: 1px solid #ffffff;
    text-align: center;
  }}
  table.hc-mini th:last-child {{ border-right: none; }}
  table.hc-mini td {{
    padding: 1px 3.5px;
    font-weight: 700;
    border-top: 1px solid #ffffff;
    border-right: 1px solid #ffffff;
    text-align: center;
  }}
  table.hc-mini td:last-child {{ border-right: none; }}
  table.hc-mini td.hc-ml {{
    text-align: left;
    background: {"rgba(15,23,42,0.60)" if is_dark else "rgba(255,255,255,0.50)"};
    color: {"#e2e8f0" if is_dark else "#000000"};
    font-weight: 600;
  }}
  .vt-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .vt-title {{ font-size: 13.5px; font-weight: 800; }}
  .vt-sub {{ font-size: 12px; font-weight: 700; white-space: nowrap; }}
  table.vt-mini {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.5px;
  }}
  table.vt-mini th, table.vt-mini td {{
    border: 1px solid {t['border']};
    padding: 5px 7px;
    text-align: center;
    font-weight: 700;
  }}
  table.vt-mini th {{ background: {hdr_bg}; }}
  table.vt-mini td.vt-m {{ text-align: left; background: {t['surface']}; }}
  .vt-note {{
    margin-top: 6px;
    font-size: 10.5px;
    opacity: 0.65;
    text-align: center;
  }}
</style>
</head>
<body>
<div class="wrap">
  <table class="qt" id="qtbl">
    <thead><tr>{"".join(thead_cells)}</tr></thead>
    <tbody>{"".join(body_rows)}</tbody>
  </table>
</div>
<div id="vt-popup"></div>
<div id="tv-ctx-menu"></div>
<div id="copy-toast"></div>
<script>
(function() {{
  const DATA = {payload_json};
  const CHARTS = {charts_json};
  const HC = {hc_cfg_json};
  const SCAN_TF = {json.dumps(scan_lbl)};
  const HTF_TF = {json.dumps(htf_lbl)};
  const popup = document.getElementById("vt-popup");
  const tbl = document.getElementById("qtbl");
  const tbody = tbl.querySelector("tbody");

  function esc(s) {{
    return String(s).replace(/[&<>"']/g, function(c) {{
      return {{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c];
    }});
  }}

  function fmtPx(v) {{
    if (v === null || v === undefined || isNaN(v)) return "";
    const av = Math.abs(v);
    if (av >= 10000) return v.toFixed(1);
    return v.toFixed(2);
  }}

  function fmtCompact(v) {{
    if (v === null || v === undefined || isNaN(v)) return "0";
    const av = Math.abs(v);
    const pf = v < 0 ? "-" : "";
    if (av >= 1e9) return pf + (av / 1e9).toFixed(2) + "B";
    if (av >= 1e6) return pf + (av / 1e6).toFixed(2) + "M";
    if (av >= 1e3) return pf + (av / 1e3).toFixed(1) + "K";
    return pf + av.toFixed(0);
  }}

  function fmtRs(v) {{
    if (v === null || v === undefined || isNaN(v)) return "";
    const av = Math.abs(v);
    if (av >= 1) return v.toFixed(2);
    if (av >= 0.05) return v.toFixed(2);
    return v.toFixed(3);
  }}

  function placePills(items, yMin, yMax, pillH) {{
    const arr = items.filter(function(it) {{ return it && isFinite(it.y); }}).map(function(it) {{
      return {{ y: Math.max(yMin, Math.min(yMax, it.y)), adjY: Math.max(yMin, Math.min(yMax, it.y)), bg: it.bg, fg: it.fg || "#ffffff", txt: it.txt, pri: it.pri || 0 }};
    }});
    arr.sort(function(a, b) {{ return a.adjY - b.adjY; }});
    for (let i = 1; i < arr.length; i++) {{
      if (arr[i].adjY - arr[i - 1].adjY < pillH + 1) {{
        arr[i].adjY = arr[i - 1].adjY + pillH + 1;
      }}
    }}
    if (arr.length && arr[arr.length - 1].adjY > yMax) {{
      const shift = arr[arr.length - 1].adjY - yMax;
      for (let i = arr.length - 1; i >= 0; i--) {{
        arr[i].adjY = Math.max(yMin, arr[i].adjY - shift);
        if (i < arr.length - 1 && arr[i + 1].adjY - arr[i].adjY < pillH + 1) {{
          arr[i].adjY = Math.max(yMin, arr[i + 1].adjY - (pillH + 1));
        }}
      }}
    }}
    return arr;
  }}

  function renderMiniTable(d, axW, hdrH) {{
    if (!d) return "";
    return '<div class="hc-mini-wrap" style="left:6px;top:' + (hdrH + 3) + 'px;">' +
      '<table class="hc-mini">' +
      '<thead><tr><th>Metric</th><th>' + esc(SCAN_TF) + '</th><th>HTF ' + esc(HTF_TF) + '</th></tr></thead>' +
      '<tbody>' +
        '<tr><td class="hc-ml">ST</td><td style="background:' + d.ch.stBg + ';">' + esc(d.ch.st) + '</td><td style="background:' + d.ht.stBg + ';">' + esc(d.ht.st) + '</td></tr>' +
        '<tr><td class="hc-ml">RSI</td><td style="background:' + d.ch.rsiBg + ';">' + esc(d.ch.rsi) + '</td><td style="background:' + d.ht.rsiBg + ';">' + esc(d.ht.rsi) + '</td></tr>' +
        '<tr><td class="hc-ml">OBV</td><td style="background:' + d.ch.obvBg + ';">' + esc(d.ch.obv) + '</td><td style="background:' + d.ht.obvBg + ';">' + esc(d.ht.obv) + '</td></tr>' +
        '<tr><td class="hc-ml">RS</td><td style="background:' + d.ch.rsBg + ';">' + esc(d.ch.rs) + '</td><td style="background:' + d.ht.rsBg + ';">' + esc(d.ht.rs) + '</td></tr>' +
        '<tr><td class="hc-ml">' + esc(d.diffLabel || "Diff") + '</td><td style="background:' + d.ch.diffBg + ';">' + esc(d.ch.diff) + '</td><td style="background:' + d.ht.diffBg + ';">' + esc(d.ht.diff) + '</td></tr>' +
      '</tbody></table></div>';
  }}

  function renderChartPanel(c, info, pw, showOverlay, emptyMsg) {{
    const D = HC.dark;
    const bg = D ? "#0f172a" : "#ffffff";
    const grid = D ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.065)";
    const divCol = D ? "#334155" : "#cbd5e1";
    const txtMain = D ? "#e2e8f0" : "#0f172a";
    const txtMut = D ? "#94a3b8" : "#475569";
    const dayCol = D ? "rgba(96,165,250,0.45)" : "rgba(37,99,235,0.48)";
    const bullFill = D ? "#0f172a" : "#ffffff";
    const bullEdge = D ? "#cbd5e1" : "#1e293b";
    const bearFill = D ? "#94a3b8" : "#334155";
    const stUp = D ? "rgba(34,197,94,0.78)" : "rgba(0,128,0,0.70)";
    const stDn = D ? "rgba(220,38,38,0.82)" : "rgba(128,0,0,0.70)";
    const stUpSolid = D ? "#22c55e" : "#008000";
    const stDnSolid = D ? "#b91c1c" : "#800000";
    const ltpCol = D ? "#e2e8f0" : "#0f172a";
    const ltpFg = D ? "#0f172a" : "#ffffff";
    const rsiCol = D ? "#a78bfa" : "#7c3aed";
    const obvCol = D ? "#f87171" : "#ef4444";
    const obvSmaCol = D ? "#38bdf8" : "#0ea5e9";
    const rsCol = D ? "#94a3b8" : "#64748b";
    const rsSmaCol = D ? "#60a5fa" : "#2563eb";

    const lowerPanes = [];
    if (HC.showRsi) lowerPanes.push("rsi");
    if (HC.showObv) lowerPanes.push("obv");
    if (HC.showRs) lowerPanes.push("rs");
    const isDbl = HC.doubleChart;
    const hdrH = 38;
    const axW = 58;
    const xH = 18;
    const lpH = isDbl ? 54 : 62;
    const gapH = 3;
    const priceH = lowerPanes.length === 3 ? (isDbl ? 245 : 265) : (lowerPanes.length === 2 ? 290 : (lowerPanes.length === 1 ? 320 : 355));
    const lowerTotal = lowerPanes.length * (lpH + gapH);
    const svgH = hdrH + priceH + lowerTotal + xH;

    if (!c || !c.bars || c.bars.length < 2) {{
      return '<div class="hc-panel hc-empty" style="width:' + pw + 'px;height:' + svgH + 'px;">' + esc(emptyMsg || "No candle data") + '</div>';
    }}

    const bars = c.bars;
    const n = bars.length;
    const leftPad = 4;
    const plotW = pw - axW - leftPad - 2;
    const step = plotW / n;
    const cw = Math.max(2, Math.min(8, Math.floor(step * 0.66)));
    const cx = function(i) {{ return leftPad + (i + 0.5) * step; }};

    // Price scale
    let pMin = Infinity, pMax = -Infinity;
    for (let i = 0; i < n; i++) {{
      const b = bars[i];
      if (b[3] > pMax) pMax = b[3];
      if (b[4] < pMin) pMin = b[4];
      if (b[6] !== null && isFinite(b[6])) {{ if (b[6] > pMax) pMax = b[6]; if (b[6] < pMin) pMin = b[6]; }}
      if (b[8] !== null && isFinite(b[8])) {{ if (b[8] > pMax) pMax = b[8]; if (b[8] < pMin) pMin = b[8]; }}
    }}
    if (!isFinite(pMin) || !isFinite(pMax) || pMax <= pMin) {{ pMin = bars[n - 1][5] * 0.99; pMax = bars[n - 1][5] * 1.01 || 1; }}
    const pPad = (pMax - pMin) * 0.06;
    pMin -= pPad; pMax += pPad;
    const pyTop = hdrH + 4;
    const pyBot = hdrH + priceH - 4;
    const yP = function(v) {{ return pyTop + (pMax - v) / (pMax - pMin) * (pyBot - pyTop); }};

    const parts = [];
    parts.push('<svg xmlns="http://www.w3.org/2000/svg" width="' + pw + '" height="' + svgH + '" viewBox="0 0 ' + pw + ' ' + svgH + '" style="display:block;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">');
    parts.push('<rect x="0" y="0" width="' + pw + '" height="' + svgH + '" fill="' + bg + '"/>');

    // Top header legend
    const last = bars[n - 1];
    const prevC = bars[n - 2][5];
    const chg = last[5] - prevC;
    const chgPct = prevC ? (chg / prevC) * 100 : 0;
    const chgCol = chg >= 0 ? stUp : stDn;
    const symLbl = info ? info.name : "";
    const chgTxt = (chg >= 0 ? "+" : "") + chg.toFixed(2) + " (" + (chgPct >= 0 ? "+" : "") + chgPct.toFixed(2) + "%)";
    parts.push('<text x="7" y="14" font-size="10.5" font-weight="700" fill="' + txtMain + '">' + esc(symLbl) + ' · ' + esc(c.tf) + ' · NSE ' +
      '<tspan font-weight="500" font-size="9.5" fill="' + txtMut + '"> O' + fmtPx(last[2]) + ' H' + fmtPx(last[3]) + ' L' + fmtPx(last[4]) + ' C' + fmtPx(last[5]) + ' </tspan>' +
      '<tspan font-weight="600" font-size="9.5" fill="' + chgCol + '">' + esc(chgTxt) + '</tspan></text>');
    const s1Bull = (c.s1 !== null) ? (last[5] > c.s1) : (c.d1 === -1);
    const s3Bull = (c.s3 !== null) ? (last[5] > c.s3) : (c.d3 === -1);
    const s1Col = s1Bull ? stUpSolid : stDnSolid;
    const s3Col = s3Bull ? stUpSolid : stDnSolid;
    parts.push('<text x="7" y="28" font-size="9.5" font-weight="600" fill="' + txtMut + '">' +
      'ST(10,3) <tspan fill="' + s3Col + '" font-weight="700">' + (c.s3 !== null ? fmtPx(c.s3) : "—") + '</tspan>' +
      '   ST(10,1) <tspan fill="' + s1Col + '" font-weight="700">' + (c.s1 !== null ? fmtPx(c.s1) : "—") + '</tspan></text>');
    parts.push('<line x1="0" y1="' + hdrH + '" x2="' + pw + '" y2="' + hdrH + '" stroke="' + grid + '" stroke-width="1"/>');

    // Price gridlines & right-axis tick labels
    const nTicks = 5;
    for (let k = 0; k <= nTicks; k++) {{
      const v = pMin + (pMax - pMin) * (k / nTicks);
      const yy = yP(v);
      if (yy < pyTop + 2 || yy > pyBot - 2) continue;
      parts.push('<line x1="' + leftPad + '" y1="' + yy.toFixed(1) + '" x2="' + (leftPad + plotW) + '" y2="' + yy.toFixed(1) + '" stroke="' + grid + '" stroke-width="1"/>');
      parts.push('<text x="' + (leftPad + plotW + 5) + '" y="' + (yy + 3).toFixed(1) + '" font-size="9" fill="' + txtMut + '">' + fmtPx(v) + '</text>');
    }}

    // Right price axis separator
    parts.push('<line x1="' + (leftPad + plotW) + '" y1="' + hdrH + '" x2="' + (leftPad + plotW) + '" y2="' + (svgH - xH) + '" stroke="' + divCol + '" stroke-width="0.8"/>');

    // Vertical day dividers + X-axis labels
    const xBase = svgH - xH;
    let lastTickX = -999;
    const dayXs = [];
    for (let i = 0; i < n; i++) {{
      const x = cx(i);
      if (bars[i][1]) {{
        dayXs.push(x);
        parts.push('<line x1="' + x.toFixed(1) + '" y1="' + hdrH + '" x2="' + x.toFixed(1) + '" y2="' + xBase + '" stroke="' + dayCol + '" stroke-width="1" stroke-dasharray="1.5 2.5"/>');
        parts.push('<text x="' + x.toFixed(1) + '" y="' + (xBase + 12) + '" font-size="9" font-weight="800" text-anchor="middle" fill="' + txtMain + '">' + esc(bars[i][1]) + '</text>');
      }}
    }}
    const minTickGap = 54;
    for (let i = 0; i < n; i++) {{
      if (bars[i][1]) continue;
      const x = cx(i);
      if (x - lastTickX < minTickGap) continue;
      let tooClose = false;
      for (let d = 0; d < dayXs.length; d++) {{ if (Math.abs(x - dayXs[d]) < 26) {{ tooClose = true; break; }} }}
      if (tooClose) continue;
      parts.push('<text x="' + x.toFixed(1) + '" y="' + (xBase + 12) + '" font-size="8.5" text-anchor="middle" fill="' + txtMut + '">' + esc(bars[i][0]) + '</text>');
      lastTickX = x;
    }}

    // ST Fill Zone (matches chart look.txt: CS1=gray 85, CS2=green 85, CS3=red 85)
    if (HC.showCloud) {{
      for (let i = 1; i < n; i++) {{
        const a = bars[i - 1], b = bars[i];
        if (a[6] === null || a[8] === null || b[6] === null || b[8] === null) continue;
        let fillC;
        if (b[7] === -1 && b[9] === -1) fillC = D ? "rgba(0,128,0,0.22)" : "rgba(0,128,0,0.15)";
        else if (b[7] === 1 && b[9] === 1) fillC = D ? "rgba(255,0,0,0.20)" : "rgba(255,0,0,0.15)";
        else fillC = D ? "rgba(128,128,128,0.18)" : "rgba(128,128,128,0.15)";
        const x1 = cx(i - 1).toFixed(1), x2 = cx(i).toFixed(1);
        const pts = x1 + "," + yP(a[6]).toFixed(1) + " " + x2 + "," + yP(b[6]).toFixed(1) + " " + x2 + "," + yP(b[8]).toFixed(1) + " " + x1 + "," + yP(a[8]).toFixed(1);
        parts.push('<polygon points="' + pts + '" fill="' + fillC + '"/>');
      }}
    }}

    // Candlesticks (TradingView hollow bull / charcoal filled bear)
    for (let i = 0; i < n; i++) {{
      const b = bars[i];
      const o = b[2], h = b[3], l = b[4], cl = b[5];
      const x = cx(i);
      const isBull = cl >= o;
      const yo = yP(o), yc = yP(cl), yh = yP(h), yl = yP(l);
      const bTop = Math.min(yo, yc);
      const bH = Math.max(1.2, Math.abs(yo - yc));
      const wickC = isBull ? bullEdge : bearFill;
      parts.push('<line x1="' + x.toFixed(1) + '" y1="' + yh.toFixed(1) + '" x2="' + x.toFixed(1) + '" y2="' + yl.toFixed(1) + '" stroke="' + wickC + '" stroke-width="0.9"/>');
      if (isBull) {{
        parts.push('<rect x="' + (x - cw / 2).toFixed(1) + '" y="' + bTop.toFixed(1) + '" width="' + cw + '" height="' + bH.toFixed(1) + '" fill="' + bullFill + '" stroke="' + bullEdge + '" stroke-width="0.9"/>');
      }} else {{
        parts.push('<rect x="' + (x - cw / 2).toFixed(1) + '" y="' + bTop.toFixed(1) + '" width="' + cw + '" height="' + bH.toFixed(1) + '" fill="' + bearFill + '" stroke="' + bearFill + '" stroke-width="0.5"/>');
      }}
    }}

    // Dual Supertrend lines — exact chart look.txt style:
    // plot.style_line (continuous across flips), linewidth=1, color = close > ST ? green(30) : maroon(30), no flip dots
    function drawStLine(valIdx) {{
      for (let i = 1; i < n; i++) {{
        const pv = bars[i - 1][valIdx], cv = bars[i][valIdx];
        if (pv === null || cv === null || !isFinite(pv) || !isFinite(cv)) continue;
        const col = (bars[i][5] > cv) ? stUp : stDn;
        parts.push('<line x1="' + cx(i - 1).toFixed(1) + '" y1="' + yP(pv).toFixed(1) + '" x2="' + cx(i).toFixed(1) + '" y2="' + yP(cv).toFixed(1) + '" stroke="' + col + '" stroke-width="1"/>');
      }}
    }}
    drawStLine(8); // Slow ST (10,3)
    drawStLine(6); // Fast ST (10,1)

    // Horizontal dotted LTP line
    const yLtp = yP(last[5]);
    if (HC.showPriceLine) {{
      parts.push('<line x1="' + leftPad + '" y1="' + yLtp.toFixed(1) + '" x2="' + (leftPad + plotW) + '" y2="' + yLtp.toFixed(1) + '" stroke="' + ltpCol + '" stroke-width="0.9" stroke-dasharray="1.5 2"/>');
    }}

    // Right-axis price pills (de-overlapped)
    const pPills = [
      {{ y: yLtp, bg: ltpCol, fg: ltpFg, txt: fmtPx(last[5]), pri: 2 }}
    ];
    if (c.s1 !== null) pPills.push({{ y: yP(c.s1), bg: s1Bull ? stUpSolid : stDnSolid, fg: "#ffffff", txt: fmtPx(c.s1), pri: 1 }});
    if (c.s3 !== null) pPills.push({{ y: yP(c.s3), bg: s3Bull ? stUpSolid : stDnSolid, fg: "#ffffff", txt: fmtPx(c.s3), pri: 0 }});
    const placedP = placePills(pPills, pyTop + 7, pyBot - 7, 13);
    for (let i = 0; i < placedP.length; i++) {{
      const p = placedP[i];
      parts.push('<rect x="' + (leftPad + plotW + 1) + '" y="' + (p.adjY - 6.5).toFixed(1) + '" width="' + (axW - 3) + '" height="13" rx="2" fill="' + p.bg + '"/>');
      parts.push('<text x="' + (leftPad + plotW + axW / 2) + '" y="' + (p.adjY + 3).toFixed(1) + '" font-size="8.6" font-weight="700" text-anchor="middle" fill="' + p.fg + '">' + esc(p.txt) + '</text>');
    }}

    // Stacked lower indicator panes
    let curY = hdrH + priceH;
    for (let pi = 0; pi < lowerPanes.length; pi++) {{
      const pType = lowerPanes[pi];
      parts.push('<line x1="0" y1="' + curY + '" x2="' + pw + '" y2="' + curY + '" stroke="' + divCol + '" stroke-width="0.9"/>');
      const pTop = curY + 13;
      const pBot = curY + lpH - 4;
      const pMidY = (pTop + pBot) / 2;

      if (pType === "rsi") {{
        let rMin = 28, rMax = 72;
        for (let i = 0; i < n; i++) {{
          const rv = bars[i][10];
          if (rv !== null && isFinite(rv)) {{ if (rv < rMin) rMin = rv; if (rv > rMax) rMax = rv; }}
        }}
        rMin -= 4; rMax += 4;
        const yR = function(v) {{ return pTop + (rMax - v) / (rMax - rMin) * (pBot - pTop); }};
        const y50 = yR(50);
        parts.push('<line x1="' + leftPad + '" y1="' + y50.toFixed(1) + '" x2="' + (leftPad + plotW) + '" y2="' + y50.toFixed(1) + '" stroke="' + txtMut + '" stroke-width="0.7" stroke-dasharray="3 3" opacity="0.65"/>');
        let dR = "";
        for (let i = 0; i < n; i++) {{
          const rv = bars[i][10];
          if (rv === null || !isFinite(rv)) continue;
          dR += (dR ? "L" : "M") + cx(i).toFixed(1) + "," + yR(rv).toFixed(1);
        }}
        if (dR) parts.push('<path d="' + dR + '" fill="none" stroke="' + rsiCol + '" stroke-width="1.15"/>');
        parts.push('<text x="7" y="' + (curY + 10) + '" font-size="8.7" font-weight="600" fill="' + txtMut + '">RSI (21) <tspan fill="' + rsiCol + '" font-weight="700">' + c.rsi.toFixed(2) + '</tspan></text>');
        const rp = placePills([{{ y: yR(c.rsi), bg: rsiCol, txt: c.rsi.toFixed(2) }}], pTop + 4, pBot - 2, 12);
        if (rp.length) {{
          parts.push('<rect x="' + (leftPad + plotW + 1) + '" y="' + (rp[0].adjY - 6).toFixed(1) + '" width="' + (axW - 3) + '" height="12" rx="2" fill="' + rp[0].bg + '"/>');
          parts.push('<text x="' + (leftPad + plotW + axW / 2) + '" y="' + (rp[0].adjY + 3).toFixed(1) + '" font-size="8.4" font-weight="700" text-anchor="middle" fill="#fff">' + rp[0].txt + '</text>');
        }}
      }} else if (pType === "obv") {{
        parts.push('<text x="7" y="' + (curY + 10) + '" font-size="8.7" font-weight="600" fill="' + txtMut + '">OBV (SMA, 50) <tspan fill="' + obvCol + '" font-weight="700">' + esc(c.obv_t) + '</tspan> <tspan fill="' + obvSmaCol + '" font-weight="700">' + esc(c.obv50_t) + '</tspan></text>');
        if (!c.hv) {{
          parts.push('<text x="' + (leftPad + plotW / 2) + '" y="' + (pMidY + 3) + '" font-size="9" text-anchor="middle" fill="' + txtMut + '">No volume data</text>');
        }} else {{
          let oMin = Infinity, oMax = -Infinity;
          for (let i = 0; i < n; i++) {{
            const a = bars[i][11], b = bars[i][12];
            if (a !== null && isFinite(a)) {{ if (a < oMin) oMin = a; if (a > oMax) oMax = a; }}
            if (b !== null && isFinite(b)) {{ if (b < oMin) oMin = b; if (b > oMax) oMax = b; }}
          }}
          if (!isFinite(oMin) || oMax <= oMin) {{ oMin = -1; oMax = 1; }}
          const oPad = (oMax - oMin) * 0.1; oMin -= oPad; oMax += oPad;
          const yO = function(v) {{ return pTop + (oMax - v) / (oMax - oMin) * (pBot - pTop); }};
          let dO = "", dS = "";
          for (let i = 0; i < n; i++) {{
            const a = bars[i][11], b = bars[i][12];
            if (a !== null && isFinite(a)) dO += (dO ? "L" : "M") + cx(i).toFixed(1) + "," + yO(a).toFixed(1);
            if (b !== null && isFinite(b)) dS += (dS ? "L" : "M") + cx(i).toFixed(1) + "," + yO(b).toFixed(1);
          }}
          if (dS) parts.push('<path d="' + dS + '" fill="none" stroke="' + obvSmaCol + '" stroke-width="1.15"/>');
          if (dO) parts.push('<path d="' + dO + '" fill="none" stroke="' + obvCol + '" stroke-width="1.05"/>');
          const lvO = bars[n - 1][11], lvS = bars[n - 1][12];
          const op = placePills([
            (lvO !== null && isFinite(lvO)) ? {{ y: yO(lvO), bg: obvCol, txt: fmtCompact(lvO) }} : null,
            (lvS !== null && isFinite(lvS)) ? {{ y: yO(lvS), bg: obvSmaCol, txt: fmtCompact(lvS) }} : null,
          ], pTop + 4, pBot - 2, 12);
          for (let k = 0; k < op.length; k++) {{
            parts.push('<rect x="' + (leftPad + plotW + 1) + '" y="' + (op[k].adjY - 6).toFixed(1) + '" width="' + (axW - 3) + '" height="12" rx="2" fill="' + op[k].bg + '"/>');
            parts.push('<text x="' + (leftPad + plotW + axW / 2) + '" y="' + (op[k].adjY + 3).toFixed(1) + '" font-size="8.0" font-weight="700" text-anchor="middle" fill="#fff">' + esc(op[k].txt) + '</text>');
          }}
        }}
      }} else if (pType === "rs") {{
        let rMin = Infinity, rMax = -Infinity;
        for (let i = 0; i < n; i++) {{
          const a = bars[i][13], b = bars[i][14];
          if (a !== null && isFinite(a)) {{ if (a < rMin) rMin = a; if (a > rMax) rMax = a; }}
          if (b !== null && isFinite(b)) {{ if (b < rMin) rMin = b; if (b > rMax) rMax = b; }}
        }}
        if (!isFinite(rMin) || rMax <= rMin) {{ rMin = 0.99; rMax = 1.01; }}
        const rPad = (rMax - rMin) * 0.1; rMin -= rPad; rMax += rPad;
        const yS = function(v) {{ return pTop + (rMax - v) / (rMax - rMin) * (pBot - pTop); }};
        let d1 = "", d2 = "";
        for (let i = 0; i < n; i++) {{
          const a = bars[i][13], b = bars[i][14];
          if (a !== null && isFinite(a)) d1 += (d1 ? "L" : "M") + cx(i).toFixed(1) + "," + yS(a).toFixed(1);
          if (b !== null && isFinite(b)) d2 += (d2 ? "L" : "M") + cx(i).toFixed(1) + "," + yS(b).toFixed(1);
        }}
        if (d2) parts.push('<path d="' + d2 + '" fill="none" stroke="' + rsSmaCol + '" stroke-width="1.15"/>');
        if (d1) parts.push('<path d="' + d1 + '" fill="none" stroke="' + rsCol + '" stroke-width="1.05"/>');
        parts.push('<text x="7" y="' + (curY + 10) + '" font-size="8.7" font-weight="600" fill="' + txtMut + '">RS / NIFTY (50) <tspan fill="' + rsCol + '" font-weight="700">' + fmtRs(c.rs) + '</tspan> <tspan fill="' + rsSmaCol + '" font-weight="700">' + fmtRs(c.rs50) + '</tspan></text>');
        const sp = placePills([
          {{ y: yS(c.rs), bg: rsCol, txt: fmtRs(c.rs) }},
          {{ y: yS(c.rs50), bg: rsSmaCol, txt: fmtRs(c.rs50) }},
        ], pTop + 4, pBot - 2, 12);
        for (let k = 0; k < sp.length; k++) {{
          parts.push('<rect x="' + (leftPad + plotW + 1) + '" y="' + (sp[k].adjY - 6).toFixed(1) + '" width="' + (axW - 3) + '" height="12" rx="2" fill="' + sp[k].bg + '"/>');
          parts.push('<text x="' + (leftPad + plotW + axW / 2) + '" y="' + (sp[k].adjY + 3).toFixed(1) + '" font-size="8.2" font-weight="700" text-anchor="middle" fill="#fff">' + esc(sp[k].txt) + '</text>');
        }}
      }}
      curY += lpH + gapH;
    }}

    parts.push('<line x1="0" y1="' + xBase + '" x2="' + pw + '" y2="' + xBase + '" stroke="' + divCol + '" stroke-width="0.9"/>');
    parts.push('</svg>');
    const miniHtml = (HC.showMiniTbl && showOverlay) ? renderMiniTable(info, axW, hdrH) : "";
    return '<div class="hc-panel" style="width:' + pw + 'px;height:' + svgH + 'px;">' + parts.join("") + miniHtml + '</div>';
  }}

  function renderPopup(rid, x, y) {{
    const d = DATA[rid];
    const ch = CHARTS[rid];
    if (HC.chartMode && ch && (ch.s || ch.h)) {{
      popup.classList.add("hc-mode");
      const vw = window.innerWidth;
      if (HC.doubleChart) {{
        const pw = Math.max(220, Math.min(HC.chartW, Math.floor((vw - 32) / 2)));
        const hMsg = 'HTF (' + HTF_TF + ') candles not loaded. Tick "Preload HTF" in sidebar.';
        popup.innerHTML = '<div class="hc-row">' +
          renderChartPanel(ch.s, d, pw, false, "Scan TF (" + SCAN_TF + ") candles not loaded.") +
          renderChartPanel(ch.h, d, pw, true, hMsg) +
          '</div>';
      }} else {{
        const pw = Math.max(220, Math.min(HC.chartW, vw - 24));
        popup.innerHTML = renderChartPanel(ch.s || ch.h, d, pw, true, "No candle data");
      }}
      popup.style.display = "block";
      movePopup(x, y);
      return;
    }}
    popup.classList.remove("hc-mode");
    if (!d) return;
    const htfNote = d.htfOk ? "" : '<div class="vt-note">Tick "Preload HTF" in sidebar to show HTF values here</div>';
    popup.innerHTML =
      '<div class="vt-head">' +
        '<div class="vt-title">' + esc(d.name) + '</div>' +
        '<div class="vt-sub">' + esc(d.ltp) + ' · <span style="color:' + d.pctColor + ';">' + esc(d.pct) + '</span></div>' +
      '</div>' +
      '<table class="vt-mini">' +
        '<thead><tr><th>Metric</th><th>Chart (' + esc(SCAN_TF) + ')</th><th>HTF (' + esc(HTF_TF) + ')</th></tr></thead>' +
        '<tbody>' +
          '<tr><td class="vt-m">ST</td><td style="background:' + d.ch.stBg + ';">' + esc(d.ch.st) + '</td><td style="background:' + d.ht.stBg + ';">' + esc(d.ht.st) + '</td></tr>' +
          '<tr><td class="vt-m">RSI</td><td style="background:' + d.ch.rsiBg + ';">' + esc(d.ch.rsi) + '</td><td style="background:' + d.ht.rsiBg + ';">' + esc(d.ht.rsi) + '</td></tr>' +
          '<tr><td class="vt-m">OBV vs SMA</td><td style="background:' + d.ch.obvBg + ';">' + esc(d.ch.obv) + '</td><td style="background:' + d.ht.obvBg + ';">' + esc(d.ht.obv) + '</td></tr>' +
          '<tr><td class="vt-m">RS / NIFTY</td><td style="background:' + d.ch.rsBg + ';">' + esc(d.ch.rs) + '</td><td style="background:' + d.ht.rsBg + ';">' + esc(d.ht.rs) + '</td></tr>' +
          '<tr><td class="vt-m">' + esc(d.diffLabel || "Diff ST(3)") + '</td><td style="background:' + d.ch.diffBg + ';">' + esc(d.ch.diff) + '</td><td style="background:' + d.ht.diffBg + ';">' + esc(d.ht.diff) + '</td></tr>' +
        '</tbody>' +
      '</table>' + htfNote;
    popup.style.display = "block";
    movePopup(x, y);
  }}

  function movePopup(x, y) {{
    const pw = popup.offsetWidth || 330;
    const ph = popup.offsetHeight || 190;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let left = x + 18;
    if (left + pw > vw - 8) left = x - pw - 14;
    if (left < 6) left = Math.max(4, Math.min(vw - pw - 4, Math.floor((vw - pw) / 2)));
    let top = y - Math.floor(ph * 0.35);
    if (top + ph > vh - 6) top = vh - ph - 6;
    if (top < 6) top = 6;
    popup.style.left = left + "px";
    popup.style.top = top + "px";
  }}

  const ctxMenu = document.getElementById("tv-ctx-menu");

  function hideCtxMenu() {{
    ctxMenu.style.display = "none";
  }}

  function openTvCtxMenu(tvRaw, x, y) {{
    const sym = String(tvRaw || "").trim().replace(/,+$/, "").trim();
    if (!sym) return;
    popup.style.display = "none";
    const chartUrl = "https://in.tradingview.com/chart/?symbol=" + encodeURIComponent(sym) + "&interval=" + encodeURIComponent(SCAN_TF);
    ctxMenu.innerHTML =
      '<div class="ctx-hdr">' + esc(sym) + '</div>' +
      '<a href="' + chartUrl + '" target="_blank" rel="noopener noreferrer" data-ctx-close="1">📈 Open Chart (' + esc(SCAN_TF) + ')</a>' +
      '<button type="button" data-ctx-copy="' + esc(sym) + '">📋 Copy Ticker</button>';
    ctxMenu.style.display = "block";
    const mw = ctxMenu.offsetWidth || 205;
    const mh = ctxMenu.offsetHeight || 115;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let left = x + 4;
    let top = y + 4;
    if (left + mw > vw - 6) left = Math.max(6, x - mw - 4);
    if (top + mh > vh - 6) top = Math.max(6, y - mh - 4);
    ctxMenu.style.left = left + "px";
    ctxMenu.style.top = top + "px";
  }}

  tbody.addEventListener("contextmenu", function(e) {{
    const td = e.target.closest("td.td-tv");
    if (!td) return;
    const tvSym = td.getAttribute("data-tv") || td.textContent;
    if (!tvSym || tvSym.trim() === "—") return;
    e.preventDefault();
    e.stopPropagation();
    openTvCtxMenu(tvSym, e.clientX, e.clientY);
  }});

  ctxMenu.addEventListener("click", function(e) {{
    const copyBtn = e.target.closest("[data-ctx-copy]");
    if (copyBtn) {{
      const txt = copyBtn.getAttribute("data-ctx-copy") || "";
      const ta = document.createElement("textarea");
      ta.value = txt;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.focus();
      ta.select();
      try {{ document.execCommand("copy"); showToast("Copied " + txt); }} catch (_) {{}}
      document.body.removeChild(ta);
      hideCtxMenu();
      return;
    }}
    if (e.target.closest("[data-ctx-close]")) {{
      setTimeout(hideCtxMenu, 30);
    }}
  }});

  document.addEventListener("mousedown", function(e) {{
    if (!ctxMenu.contains(e.target)) hideCtxMenu();
  }});
  document.addEventListener("keydown", function(e) {{
    if (e.key === "Escape") hideCtxMenu();
  }});
  document.querySelector(".wrap").addEventListener("scroll", hideCtxMenu);

  tbody.addEventListener("mouseover", function(e) {{
    const td = e.target.closest("td.td-sym");
    if (!td) return;
    renderPopup(td.getAttribute("data-rid"), e.clientX, e.clientY);
  }});
  tbody.addEventListener("mousemove", function(e) {{
    const td = e.target.closest("td.td-sym");
    if (!td) {{ popup.style.display = "none"; return; }}
    if (popup.style.display === "block") movePopup(e.clientX, e.clientY);
  }});
  tbody.addEventListener("mouseout", function(e) {{
    const td = e.target.closest("td.td-sym");
    if (!td) return;
    if (!td.contains(e.relatedTarget)) popup.style.display = "none";
  }});

  // Spreadsheet-style Click / Shift+Click / Drag cell & column selection + Ctrl+C copy
  const toast = document.getElementById("copy-toast");
  let anchorPos = null;
  let focusPos = null;
  let isDragging = false;
  let toastTimer = null;

  function showToast(msg) {{
    toast.textContent = msg;
    toast.style.display = "block";
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function() {{ toast.style.display = "none"; }}, 1200);
  }}

  function getCellPos(td) {{
    if (!td || !td.parentElement) return null;
    const rows = Array.from(tbody.querySelectorAll("tr"));
    const r = rows.indexOf(td.parentElement);
    const c = td.cellIndex;
    if (r < 0 || c < 0) return null;
    return {{ r: r, c: c }};
  }}

  function clearSelection() {{
    tbody.querySelectorAll("td.cell-sel, td.cell-anchor").forEach(function(el) {{
      el.classList.remove("cell-sel", "cell-anchor");
    }});
    anchorPos = null;
    focusPos = null;
  }}

  function applySelection() {{
    tbody.querySelectorAll("td.cell-sel, td.cell-anchor").forEach(function(el) {{
      el.classList.remove("cell-sel", "cell-anchor");
    }});
    if (!anchorPos || !focusPos) return;
    const r1 = Math.min(anchorPos.r, focusPos.r);
    const r2 = Math.max(anchorPos.r, focusPos.r);
    const c1 = Math.min(anchorPos.c, focusPos.c);
    const c2 = Math.max(anchorPos.c, focusPos.c);
    const rows = tbody.querySelectorAll("tr");
    for (let r = r1; r <= r2; r++) {{
      const tr = rows[r];
      if (!tr) continue;
      for (let c = c1; c <= c2; c++) {{
        const cell = tr.children[c];
        if (!cell) continue;
        cell.classList.add("cell-sel");
        if (r === anchorPos.r && c === anchorPos.c) cell.classList.add("cell-anchor");
      }}
    }}
  }}

  function getSelectedText() {{
    if (!anchorPos || !focusPos) return {{ text: "", count: 0 }};
    const r1 = Math.min(anchorPos.r, focusPos.r);
    const r2 = Math.max(anchorPos.r, focusPos.r);
    const c1 = Math.min(anchorPos.c, focusPos.c);
    const c2 = Math.max(anchorPos.c, focusPos.c);
    const rows = tbody.querySelectorAll("tr");
    const lines = [];
    let count = 0;
    for (let r = r1; r <= r2; r++) {{
      const tr = rows[r];
      if (!tr) continue;
      const vals = [];
      for (let c = c1; c <= c2; c++) {{
        const cell = tr.children[c];
        if (!cell) continue;
        vals.push(cell.textContent.trim());
        count++;
      }}
      lines.push(vals.join("\\t"));
    }}
    return {{ text: lines.join("\\n"), count: count }};
  }}

  function copySelectedToClipboard(ev) {{
    const res = getSelectedText();
    if (!res.count) return;
    if (ev && ev.clipboardData) {{
      ev.preventDefault();
      ev.clipboardData.setData("text/plain", res.text);
      showToast("Copied " + res.count + (res.count === 1 ? " cell" : " cells"));
      return;
    }}
    // Fallback for keydown inside sandboxed iframe
    const ta = document.createElement("textarea");
    ta.value = res.text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    ta.style.top = "0";
    ta.style.left = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    let ok = false;
    try {{ ok = document.execCommand("copy"); }} catch (_) {{ ok = false; }}
    document.body.removeChild(ta);
    if (!ok && navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(res.text).then(function() {{
        showToast("Copied " + res.count + (res.count === 1 ? " cell" : " cells"));
      }}).catch(function() {{}});
    }} else if (ok) {{
      showToast("Copied " + res.count + (res.count === 1 ? " cell" : " cells"));
    }}
  }}

  tbody.addEventListener("mousedown", function(e) {{
    if (e.button !== 0) return;
    const td = e.target.closest("td");
    if (!td) return;
    const pos = getCellPos(td);
    if (!pos) return;
    e.preventDefault();
    window.focus();
    if (e.shiftKey && anchorPos) {{
      focusPos = pos;
    }} else {{
      anchorPos = pos;
      focusPos = pos;
      isDragging = true;
    }}
    applySelection();
  }});

  tbody.addEventListener("mouseenter", function(e) {{
    if (!isDragging || !anchorPos) return;
    const td = e.target.closest("td");
    if (!td) return;
    const pos = getCellPos(td);
    if (!pos) return;
    focusPos = pos;
    applySelection();
  }}, true);

  document.addEventListener("mouseup", function() {{ isDragging = false; }});

  document.addEventListener("keydown", function(e) {{
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "c") {{
      if (anchorPos && focusPos) {{
        e.preventDefault();
        copySelectedToClipboard(null);
      }}
    }} else if (e.key === "Escape") {{
      clearSelection();
    }}
  }});

  document.addEventListener("copy", function(e) {{
    if (anchorPos && focusPos) copySelectedToClipboard(e);
  }});

  // Client-side column sorting (instant, no server rerun)
  let sortCol = -1, sortAsc = false;
  tbl.querySelectorAll("thead th").forEach(function(th) {{
    th.addEventListener("click", function() {{
      clearSelection();
      const col = parseInt(th.getAttribute("data-col"), 10);
      const isNum = th.getAttribute("data-type") === "num";
      if (sortCol === col) sortAsc = !sortAsc;
      else {{ sortCol = col; sortAsc = !isNum; }}
      tbl.querySelectorAll("thead th").forEach(function(h) {{ h.classList.remove("sort-asc", "sort-desc"); }});
      th.classList.add(sortAsc ? "sort-asc" : "sort-desc");
      const rows = Array.from(tbody.querySelectorAll("tr"));
      rows.sort(function(a, b) {{
        const av = a.children[col].getAttribute("data-val") || "";
        const bv = b.children[col].getAttribute("data-val") || "";
        if (isNum) {{
          const an = av === "" ? -Infinity : parseFloat(av);
          const bn = bv === "" ? -Infinity : parseFloat(bv);
          return sortAsc ? (an - bn) : (bn - an);
        }}
        return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      }});
      rows.forEach(function(r, idx) {{
        r.children[0].textContent = String(idx + 1);
        r.children[0].setAttribute("data-val", String(idx + 1));
        tbody.appendChild(r);
      }});
    }});
  }});
}})();
</script>
</body>
</html>"""

    st.iframe(html_doc, width="stretch", height=iframe_h)


def _render_kpis(df_raw: pd.DataFrame, sf: Dict[str, Any], scope_label: Optional[str] = None) -> None:
    df = df_raw[df_raw["HasData"] == True].copy() if not df_raw.empty else pd.DataFrame()  # noqa: E712
    total = len(df)
    st_bull = int((df["st_state"] == 1).sum()) if total else 0
    st_bear = int((df["st_state"] == -1).sum()) if total else 0
    tz_bull = int((df["sig"] == 1).sum()) if total else 0
    tz_bear = int((df["sig"] == -1).sum()) if total else 0
    bo_up = int((df["bo_dir"] == 1).sum()) if total else 0
    bo_dn = int((df["bo_dir"] == -1).sum()) if total else 0

    top_str, top_sub = "—", "No data"
    if total:
        top_row = df.loc[df["% CHG"].idxmax()]
        top_str = str(top_row["Symbol"])
        top_sub = f"{top_row['% CHG']:+.2f}%"

    chips = [
        f"Group: {scope_label or sf['group_sel']}",
        f"TF: {sf['scan_tf']}",
        f"BO: {sf['bo_period']} ({sf['bo_candle_size']:.2f}%)",
        f"Sort: {sf['sort_by']}",
    ]
    if sf["use_ltp_flt"]:
        chips.append(f"LTP > {sf['ltp_flt_val']:.0f}")
    if sf["use_st_flt"]:
        chips.append("+/- Both ST Only")
    if sf["use_rsi_flt"]:
        chips.append(f"RSI {sf['rsi_min']:.0f}–{sf['rsi_max']:.0f}")
    if sf["use_time_flt"]:
        chips.append(f"T-Zero {sf['time_start']}–{sf['time_end']}")
    st.markdown(
        '<div class="qf-active-bar">' + "".join(f'<span class="qf-chip">{c}</span>' for c in chips) + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(f"""
<div class="qf-kpi-grid">
    <div class="qf-kpi-card">
        <div class="qf-kpi-label">Scanned Symbols</div>
        <div class="qf-kpi-value">{total}</div>
        <div class="qf-kpi-sub">with valid data</div>
    </div>
    <div class="qf-kpi-card">
        <div class="qf-kpi-label">DX-Trend (Both ST)</div>
        <div class="qf-kpi-value"><span style="color:{THEME['kpi_green']};">{st_bull}</span> / <span style="color:{THEME['kpi_red']};">{st_bear}</span></div>
        <div class="qf-kpi-sub">Bull / Bear</div>
    </div>
    <div class="qf-kpi-card">
        <div class="qf-kpi-label">T-Zero Aligned (4/4)</div>
        <div class="qf-kpi-value"><span style="color:{THEME['kpi_green']};">{tz_bull}</span> / <span style="color:{THEME['kpi_red']};">{tz_bear}</span></div>
        <div class="qf-kpi-sub">ST · RSI · OBV · RS</div>
    </div>
    <div class="qf-kpi-card">
        <div class="qf-kpi-label">BO Up / BO Down</div>
        <div class="qf-kpi-value"><span style="color:{THEME['kpi_green']};">{bo_up}</span> / <span style="color:{THEME['kpi_red']};">{bo_dn}</span></div>
        <div class="qf-kpi-sub">{sf['bo_period']} High/Low</div>
    </div>
    <div class="qf-kpi-card">
        <div class="qf-kpi-label">Top Mover</div>
        <div class="qf-kpi-value" style="font-size:1.1rem;">{top_str}</div>
        <div class="qf-kpi-sub" style="color:{THEME['kpi_green']};font-weight:700;">{top_sub}</div>
    </div>
</div>
""", unsafe_allow_html=True)


def _fetch_single_htf_cached(
    inst_keys: Dict[str, str],
    api_provider: str,
    access_token: str,
    htf: str,
) -> Optional[pd.DataFrame]:
    k_field = _key_field(api_provider)
    inst_key = inst_keys.get(k_field, "")
    if not inst_key or not access_token:
        return None
    cache_key = (inst_key, api_provider, htf)
    htf_cache = st.session_state.setdefault("_vt_htf_cache", {})
    if cache_key not in htf_cache:
        if api_provider == "Upstox":
            htf_cache[cache_key] = fetch_candles_upstox(inst_key, access_token, scan_tf=htf)
        elif api_provider == "AliceBlue":
            htf_cache[cache_key] = fetch_candles_aliceblue(inst_key, access_token, scan_tf=htf)
        else:
            htf_cache[cache_key] = fetch_candles_definedge(inst_key, access_token, scan_tf=htf)
    return htf_cache.get(cache_key)


@st.dialog("Q-Trend Value Table", width="medium")
def _show_value_table_dialog(
    row_data: Dict[str, Any],
    sf: Dict[str, Any],
    popup_ctx: Dict[str, Any],
) -> None:
    """Popup Q-Trend Value Table comparing Chart TF vs HTF for the clicked row."""
    sym = str(row_data.get("Symbol", ""))
    opt_type = str(row_data.get("OptionType", "") or "")
    strike = row_data.get("StrikePrice")
    if opt_type and strike is not None and not pd.isna(strike):
        strike_str = f"{float(strike):g}"
        title_label = f"{sym} {strike_str} {opt_type}"
    else:
        title_label = sym

    ltp_v = row_data.get("LTP", np.nan)
    pct_v = row_data.get("% CHG", np.nan)
    ltp_txt = f"₹{float(ltp_v):.2f}" if (ltp_v is not None and not pd.isna(ltp_v)) else "—"
    pct_txt = f"{float(pct_v):+.2f}%" if (pct_v is not None and not pd.isna(pct_v)) else "—"
    pct_color = THEME["kpi_green"] if (pct_v is not None and not pd.isna(pct_v) and float(pct_v) >= 0) else THEME["kpi_red"]

    hdr_l, hdr_r = st.columns([2.2, 1.0], vertical_alignment="center")
    hdr_l.markdown(
        f'<div style="font-size:1.15rem;font-weight:700;">{title_label}</div>'
        f'<div style="font-size:0.88rem;opacity:0.85;">LTP: <strong>{ltp_txt}</strong> · '
        f'<span style="color:{pct_color};font-weight:700;">{pct_txt}</span></div>',
        unsafe_allow_html=True,
    )
    default_htf = str(sf.get("htf_tf", "60"))
    htf = hdr_r.selectbox(
        "HTF",
        options=HTF_OPTIONS,
        index=HTF_OPTIONS.index(default_htf) if default_htf in HTF_OPTIONS else 2,
        key=f"vt_dlg_htf_{row_data.get('candle_key', sym)}",
    )

    api_provider = popup_ctx.get("api_provider", "Upstox")
    access_token = popup_ctx.get("access_token", "")
    bench_inst = popup_ctx.get("bench_inst")
    df_bench_scan = popup_ctx.get("df_bench_scan")
    candle_map = popup_ctx.get("candle_map", {}) or {}
    c_key = str(row_data.get("candle_key", sym))
    df_chart = candle_map.get(c_key)

    if df_chart is None or df_chart.empty:
        st.info("OHLCV candles are not loaded for this symbol yet. Log in or click Retry Missing Candles.")
        return

    df_htf = None
    df_bench_htf = None
    if access_token:
        inst_keys = {
            "upstox_key": str(row_data.get("upstox_key", "")),
            "definedge_key": str(row_data.get("definedge_key", "")),
            "aliceblue_key": str(row_data.get("aliceblue_key", "")),
        }
        with st.spinner(f"Loading HTF ({htf}) candles..."):
            df_htf = _fetch_single_htf_cached(inst_keys, api_provider, access_token, htf)
            if bench_inst:
                df_bench_htf = _fetch_single_htf_cached(bench_inst, api_provider, access_token, htf)

    vt = compute_value_table_metrics(df_chart, df_htf, df_bench_scan, df_bench_htf)
    ch, ht = vt["chart"], vt["htf"]
    t = THEME

    def _st_bg(info: Dict[str, Any]) -> str:
        if not info.get("ok"):
            return t["gray_bg"]
        return t["green_bg"] if info["st_state"] == 1 else (t["red_bg"] if info["st_state"] == -1 else t["gray_bg"])

    def _b_bg(info: Dict[str, Any], flag_key: str) -> str:
        if not info.get("ok"):
            return t["gray_bg"]
        return t["green_bg"] if info.get(flag_key) else t["red_bg"]

    def _txt(info: Dict[str, Any], k: str) -> str:
        return str(info.get(k, "—")) if info.get("ok") else "—"

    st.markdown(f"""
<table class="qf-vt-table">
    <thead>
        <tr>
            <th>Metric</th>
            <th>Chart ({sf['scan_tf']})</th>
            <th>HTF ({htf})</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>ST</td>
            <td style="background:{_st_bg(ch)};">{_txt(ch, 'st_text')}</td>
            <td style="background:{_st_bg(ht)};">{_txt(ht, 'st_text')}</td>
        </tr>
        <tr>
            <td>RSI</td>
            <td style="background:{_b_bg(ch, 'rsi_bull')};">{_txt(ch, 'rsi_text')}</td>
            <td style="background:{_b_bg(ht, 'rsi_bull')};">{_txt(ht, 'rsi_text')}</td>
        </tr>
        <tr>
            <td>OBV vs SMA</td>
            <td style="background:{_b_bg(ch, 'obv_bull')};">{_txt(ch, 'obv_text')}</td>
            <td style="background:{_b_bg(ht, 'obv_bull')};">{_txt(ht, 'obv_text')}</td>
        </tr>
        <tr>
            <td>RS / NIFTY</td>
            <td style="background:{_b_bg(ch, 'rs_bull')};">{_txt(ch, 'rs_text')}</td>
            <td style="background:{_b_bg(ht, 'rs_bull')};">{_txt(ht, 'rs_text')}</td>
        </tr>
    </tbody>
</table>
""", unsafe_allow_html=True)
    st.caption("Click outside or press Esc to close · Select any other row to inspect it.")


# =====================================================================
# SCAN RUNNERS
# =====================================================================
def _get_group_symbols(group_sel: str) -> List[str]:
    if group_sel == "All Groups":
        seen = set()
        out = []
        for syms in STOCK_GROUPS.values():
            for s in syms:
                if s not in seen:
                    out.append(s)
                    seen.add(s)
        return out
    return STOCK_GROUPS.get(group_sel, [])


def _get_all_fo_stock_symbols(fo_df: pd.DataFrame) -> List[str]:
    if fo_df.empty or "underlying_symbol" not in fo_df.columns:
        return []
    syms = fo_df["underlying_symbol"].dropna().astype(str).str.upper().str.strip().unique().tolist()
    return sorted(syms)


def _ensure_benchmark_candles(
    bench_inst: Optional[Dict[str, str]],
    api_provider: str,
    access_token: str,
    scan_tf: str,
    bo_period: str,
    max_back_days: int,
    force_fetch: bool = False,
) -> Optional[pd.DataFrame]:
    if not bench_inst or not access_token:
        return None
    ctx = (api_provider, scan_tf, bo_period, int(max_back_days))
    if force_fetch or st.session_state.get("_bench_ctx") != ctx:
        if api_provider == "Upstox":
            df_b = fetch_candles_upstox(
                bench_inst["upstox_key"], access_token,
                scan_tf=scan_tf, bo_mode=bo_period, max_back_days=max_back_days,
            )
        elif api_provider == "AliceBlue":
            df_b = fetch_candles_aliceblue(
                bench_inst["aliceblue_key"], access_token,
                scan_tf=scan_tf, bo_mode=bo_period, max_back_days=max_back_days,
            )
        else:
            df_b = fetch_candles_definedge(
                bench_inst["definedge_key"], access_token,
                scan_tf=scan_tf, bo_mode=bo_period, max_back_days=max_back_days,
            )
        st.session_state["_bench_ctx"] = ctx
        st.session_state["_bench_df"] = df_b
    return st.session_state.get("_bench_df")


def run_equity_index_scan(
    instruments: List[Dict[str, str]],
    sf: Dict[str, Any],
    api_provider: str,
    access_token: str,
    ws_creds: Optional[Dict[str, str]],
    use_candles: bool,
    cm_ohlc_map: Dict[str, Dict[str, float]],
    df_bench: Optional[pd.DataFrame],
    fetch_live: bool,
    cache_label: str,
    auto_fetch_candles: bool = True,
) -> pd.DataFrame:
    if not instruments:
        return pd.DataFrame()

    key_field = _key_field(api_provider)
    all_keys = [i[key_field] for i in instruments]
    max_bd = max(int(sf["cr_back_days"]), int(sf["st_cr_back_days"]))

    ltp_map: Dict[str, float] = {}
    if access_token:
        snap_key = f"_ltp_snap_{cache_label}"
        cached = st.session_state.get(snap_key, {})
        has_all_keys = isinstance(cached, dict) and all(k in cached for k in all_keys)
        if fetch_live or not has_all_keys:
            fetched = fetch_ltp(all_keys, access_token, provider=api_provider, ws_creds=ws_creds)
            if fetched:
                save_ltp_cache(fetched)
                merged = dict(cached) if isinstance(cached, dict) else {}
                merged.update(fetched)
                st.session_state[snap_key] = merged
                ltp_map = merged
            else:
                ltp_map = cached or load_ltp_cache()
                if not ltp_map:
                    st.warning(f"⚠️ Live LTP fetch from {api_provider} returned no data. Using latest candle close / Bhavcopy price.")
        else:
            ltp_map = cached
    else:
        ltp_map = load_ltp_cache()

    c_ctx = (cache_label, api_provider, sf["scan_tf"], sf["bo_period"], max_bd)
    c_store_key = f"_candles_{cache_label}"
    c_ctx_key = f"_cctx_{cache_label}"
    if st.session_state.get(c_ctx_key) != c_ctx:
        st.session_state[c_store_key] = {}
        st.session_state[c_ctx_key] = c_ctx

    candle_map: Dict[str, pd.DataFrame] = dict(st.session_state.get(c_store_key, {}))
    if use_candles and access_token and auto_fetch_candles:
        missing_insts = [i for i in instruments if i["symbol"] not in candle_map]
        cached_insts = [i for i in instruments if i["symbol"] in candle_map]
        if missing_insts:
            if sf.get("use_ltp_flt"):
                min_l = float(sf.get("ltp_flt_val", 0.0))
                filtered_missing = [i for i in missing_insts if ltp_map.get(i[key_field], 0.0) > min_l]
                if filtered_missing:
                    missing_insts = filtered_missing
            if len(missing_insts) <= 20:
                with st.spinner(f"Loading candles for {len(missing_insts)} {cache_label}..."):
                    fetched_c = fetch_candles_batch(
                        missing_insts, access_token, provider=api_provider,
                        scan_tf=sf["scan_tf"], bo_mode=sf["bo_period"], max_back_days=max_bd,
                    )
                if fetched_c:
                    candle_map.update(fetched_c)
                    st.session_state[c_store_key] = candle_map
            else:
                prog = st.progress(0.0, text=f"Loading {cache_label} candles 0/{len(missing_insts)}...")
                chunk_size = 20
                for start_i in range(0, len(missing_insts), chunk_size):
                    batch = missing_insts[start_i : start_i + chunk_size]
                    fetched_c = fetch_candles_batch(
                        batch, access_token, provider=api_provider,
                        scan_tf=sf["scan_tf"], bo_mode=sf["bo_period"], max_back_days=max_bd,
                    )
                    if fetched_c:
                        candle_map.update(fetched_c)
                        st.session_state[c_store_key] = candle_map
                    done = min(start_i + chunk_size, len(missing_insts))
                    prog.progress(done / len(missing_insts), text=f"Loading {cache_label} candles {done}/{len(missing_insts)}...")
                prog.empty()
        if fetch_live and cached_insts and api_provider in ("Upstox", "AliceBlue") and sf["scan_tf"] != "D":
            # Fast incremental refresh: only today's forming candles (skipped automatically when market is closed)
            candle_map = fetch_intraday_update_batch(
                cached_insts, candle_map, access_token,
                provider=api_provider, scan_tf=sf["scan_tf"],
            )
            st.session_state[c_store_key] = candle_map

    bench_last_ts = int(df_bench["timestamp"].iloc[-1].timestamp()) if (df_bench is not None and not df_bench.empty) else 0
    bench_last_c = round(float(df_bench["close"].iloc[-1]), 2) if (df_bench is not None and not df_bench.empty) else 0.0
    analysis_cache: Dict[Any, Dict[str, Any]] = st.session_state.setdefault(f"_acache_{cache_label}", {})
    rows = []
    for inst in instruments:
        sym = inst["symbol"]
        nse_sym = inst["nse_symbol"]
        live_p = float(ltp_map.get(inst[key_field]) or ltp_map.get(str(inst[key_field]).upper()) or 0.0)
        df_c = candle_map.get(sym)

        if df_c is not None and not df_c.empty:
            c_last_ts = int(df_c["timestamp"].iloc[-1].timestamp())
            c_last_c = round(float(df_c["close"].iloc[-1]), 2)
            a_key = (
                sym, c_last_ts, len(df_c), c_last_c, round(live_p, 2), bench_last_ts, bench_last_c,
                sf["scan_tf"], sf["bo_period"], float(sf["bo_candle_size"]),
                int(sf["cr_back_days"]), int(sf["st_cr_back_days"]),
                bool(sf.get("dx_both_st_cross", True)),
            )
            row = analysis_cache.get(a_key)
            if row is None:
                row = analyze_symbol_from_candles(
                    symbol=sym,
                    df_candles=df_c,
                    df_bench=df_bench,
                    scan_tf=sf["scan_tf"],
                    bo_period=sf["bo_period"],
                    bo_candle_size=float(sf["bo_candle_size"]),
                    cr_back_days=int(sf["cr_back_days"]),
                    st_cr_back_days=int(sf["st_cr_back_days"]),
                    live_ltp=live_p if live_p > 0 else None,
                    dx_both_st_cross=bool(sf.get("dx_both_st_cross", True)),
                )
                analysis_cache[a_key] = row
        else:
            ohlc = cm_ohlc_map.get(nse_sym.upper()) or cm_ohlc_map.get(sym.upper())
            if ohlc:
                fallback_ltp = live_p if live_p > 0 else ohlc.get("last_price", ohlc["cur_close"])
                row = analyze_symbol_from_ohlc(
                    symbol=sym,
                    ltp=fallback_ltp,
                    prev_day_close=ohlc.get("prev_day_close"),
                    bo_prev_h=ohlc.get("bo_prev_h"),
                    bo_prev_l=ohlc.get("bo_prev_l"),
                )
            elif live_p > 0:
                row = analyze_symbol_from_ohlc(
                    symbol=sym,
                    ltp=live_p,
                    prev_day_close=None,
                    bo_prev_h=None,
                    bo_prev_l=None,
                )
            else:
                row = {"Symbol": sym, "HasData": False}
        row = dict(row)
        row["candle_key"] = sym
        row["upstox_key"] = inst.get("upstox_key", "")
        row["definedge_key"] = inst.get("definedge_key", "")
        row["aliceblue_key"] = inst.get("aliceblue_key", "")
        if cache_label == "stocks":
            row["Tradingview Scrip"] = f"NSE:{sym},"
            row["Trade Point Scrip"] = f"{sym}-EQ"
            row["Broker Scrip"] = f"{sym} EQ"
        elif cache_label == "indices":
            row["Tradingview Scrip"] = f"NSE:{sym},"
            row["Trade Point Scrip"] = sym
            row["Broker Scrip"] = sym
        rows.append(row)

    if len(analysis_cache) > 1500:
        analysis_cache.clear()

    return pd.DataFrame(rows)


def run_fo_qtrend_scan(
    df_fo: pd.DataFrame,
    sf: Dict[str, Any],
    api_provider: str,
    access_token: str,
    ws_creds: Optional[Dict[str, str]],
    use_candles: bool,
    df_bench: Optional[pd.DataFrame],
    fetch_live: bool,
    auto_fetch_candles: bool = True,
) -> pd.DataFrame:
    if df_fo.empty:
        return pd.DataFrame()

    key_field = _key_field(api_provider)
    all_keys = df_fo[key_field].dropna().unique().tolist()
    max_bd = max(int(sf["cr_back_days"]), int(sf["st_cr_back_days"]))

    ltp_map: Dict[str, float] = {}
    if access_token:
        cached = st.session_state.get("_ltp_snap_fo", {})
        has_all_keys = isinstance(cached, dict) and all(k in cached for k in all_keys)
        if fetch_live or not has_all_keys:
            fetched = fetch_ltp(all_keys, access_token, provider=api_provider, ws_creds=ws_creds)
            if fetched:
                save_ltp_cache(fetched)
                merged_ltp = dict(cached) if isinstance(cached, dict) else {}
                merged_ltp.update(fetched)
                st.session_state["_ltp_snap_fo"] = merged_ltp
                ltp_map = merged_ltp
            else:
                ltp_map = cached or load_ltp_cache()
                if not ltp_map:
                    st.warning(f"⚠️ Live Option LTP fetch from {api_provider} returned no data. Using F&O Bhavcopy price.")
        else:
            ltp_map = cached
    else:
        ltp_map = load_ltp_cache()

    c_ctx = (api_provider, sf["scan_tf"], sf["bo_period"], max_bd)
    if st.session_state.get("_fo_candle_ctx") != c_ctx:
        st.session_state["_fo_candles"] = {}
        st.session_state["_fo_candle_ctx"] = c_ctx

    fo_candle_map: Dict[str, pd.DataFrame] = dict(st.session_state.get("_fo_candles", {}))
    if use_candles and access_token and auto_fetch_candles:
        recs_all = df_fo.to_dict("records")
        missing_recs = [
            rec for rec in recs_all
            if rec.get(key_field) and rec.get(key_field) not in fo_candle_map
        ]
        cached_recs = [
            rec for rec in recs_all
            if rec.get(key_field) and rec.get(key_field) in fo_candle_map
        ]
        if missing_recs:
            def _to_inst(rec: Dict[str, Any]) -> Dict[str, str]:
                return {
                    "symbol": rec[key_field],
                    "upstox_key": rec["upstox_key"],
                    "definedge_key": rec["definedge_key"],
                    "aliceblue_key": rec.get("aliceblue_key", rec["definedge_key"]),
                }

            if len(missing_recs) <= 20:
                insts = [_to_inst(rec) for rec in missing_recs]
                with st.spinner(f"Loading candles for {len(insts)} option contracts..."):
                    fetched_c = fetch_candles_batch(
                        insts, access_token, provider=api_provider,
                        scan_tf=sf["scan_tf"], bo_mode=sf["bo_period"], max_back_days=max_bd,
                    )
                if fetched_c:
                    fo_candle_map.update(fetched_c)
                    st.session_state["_fo_candles"] = fo_candle_map
            else:
                prog = st.progress(0.0, text=f"Loading option candles 0/{len(missing_recs)}...")
                chunk_size = 20
                for start_i in range(0, len(missing_recs), chunk_size):
                    batch_recs = missing_recs[start_i : start_i + chunk_size]
                    insts = [_to_inst(rec) for rec in batch_recs]
                    fetched_c = fetch_candles_batch(
                        insts, access_token, provider=api_provider,
                        scan_tf=sf["scan_tf"], bo_mode=sf["bo_period"], max_back_days=max_bd,
                    )
                    if fetched_c:
                        fo_candle_map.update(fetched_c)
                        st.session_state["_fo_candles"] = fo_candle_map
                    done = min(start_i + chunk_size, len(missing_recs))
                    prog.progress(done / len(missing_recs), text=f"Loading option candles {done}/{len(missing_recs)}...")
                prog.empty()
        if fetch_live and cached_recs and api_provider in ("Upstox", "AliceBlue") and sf["scan_tf"] != "D":
            insts = [
                {
                    "symbol": rec[key_field],
                    "upstox_key": rec["upstox_key"],
                    "definedge_key": rec["definedge_key"],
                    "aliceblue_key": rec.get("aliceblue_key", rec["definedge_key"]),
                }
                for rec in cached_recs
            ]
            fo_candle_map = fetch_intraday_update_batch(
                insts, fo_candle_map, access_token,
                provider=api_provider, scan_tf=sf["scan_tf"],
            )
            st.session_state["_fo_candles"] = fo_candle_map

    bench_last_ts = int(df_bench["timestamp"].iloc[-1].timestamp()) if (df_bench is not None and not df_bench.empty) else 0
    bench_last_c = round(float(df_bench["close"].iloc[-1]), 2) if (df_bench is not None and not df_bench.empty) else 0.0
    analysis_cache: Dict[Any, Dict[str, Any]] = st.session_state.setdefault("_acache_fo", {})
    rows = []
    for rec in df_fo.to_dict("records"):
        k = rec.get(key_field, "")
        live_p = float(ltp_map.get(k, 0.0) or 0.0)
        last_p = float(rec.get("LastPrice", 0.0) or 0.0)
        cur_c = float(rec.get("CurClose", 0.0) or 0.0)
        ltp = live_p if live_p > 0 else (last_p if last_p > 0 else cur_c)
        df_c = fo_candle_map.get(k)

        if df_c is not None and not df_c.empty:
            c_last_ts = int(df_c["timestamp"].iloc[-1].timestamp())
            c_last_c = round(float(df_c["close"].iloc[-1]), 2)
            a_key = (
                k, c_last_ts, len(df_c), c_last_c, round(live_p, 2), bench_last_ts, bench_last_c,
                sf["scan_tf"], sf["bo_period"], float(sf["bo_candle_size"]),
                int(sf["cr_back_days"]), int(sf["st_cr_back_days"]),
                bool(sf.get("dx_both_st_cross", True)),
            )
            cached_res = analysis_cache.get(a_key)
            if cached_res is None:
                cached_res = analyze_symbol_from_candles(
                    symbol=str(rec["Symbol"]),
                    df_candles=df_c,
                    df_bench=df_bench,
                    scan_tf=sf["scan_tf"],
                    bo_period=sf["bo_period"],
                    bo_candle_size=float(sf["bo_candle_size"]),
                    cr_back_days=int(sf["cr_back_days"]),
                    st_cr_back_days=int(sf["st_cr_back_days"]),
                    live_ltp=live_p if live_p > 0 else None,
                    dx_both_st_cross=bool(sf.get("dx_both_st_cross", True)),
                )
                analysis_cache[a_key] = cached_res
            res = dict(cached_res)
        else:
            res = analyze_symbol_from_ohlc(
                symbol=str(rec["Symbol"]),
                ltp=ltp,
                prev_day_close=float(rec.get("PrevDayClose", cur_c)),
                bo_prev_h=float(rec.get("BO_PrevHigh", np.nan)),
                bo_prev_l=float(rec.get("BO_PrevLow", np.nan)),
            )

        res["OptionType"] = rec["OptionType"]
        res["StrikePrice"] = float(rec["StrikePrice"])
        res["Lot Size"] = int(rec.get("Lot Size", 0) or 0)
        res["candle_key"] = k
        res["upstox_key"] = rec.get("upstox_key", "")
        res["definedge_key"] = rec.get("definedge_key", "")
        res["aliceblue_key"] = rec.get("aliceblue_key", rec.get("definedge_key", ""))
        for col in ("Tradingview Scrip", "Trade Point Scrip", "Broker Scrip"):
            if col in rec:
                res[col] = rec[col]
        rows.append(res)

    if len(analysis_cache) > 2000:
        analysis_cache.clear()

    return pd.DataFrame(rows)


# =====================================================================
# AUTH & SIDEBAR
# =====================================================================
def has_secret(key: str) -> bool:
    try:
        return key in st.secrets
    except st.errors.StreamlitSecretNotFoundError:
        return False


def _render_manual_upload(target_key: str, label: str, widget_key: str, success_label: str, accept_multiple: bool = False) -> None:
    session_key = f"_last_upload_{widget_key}"
    msg_key = f"_upload_msg_{widget_key}"
    with st.expander("Manual Upload", expanded=False):
        if msg_key in st.session_state:
            st.success(st.session_state.pop(msg_key))
        uploaded = st.file_uploader(
            label, type=["csv", "zip"], accept_multiple_files=accept_multiple, key=widget_key
        )
        if not uploaded:
            st.session_state.pop(session_key, None)
            return
        files = uploaded if isinstance(uploaded, list) else [uploaded]
        sig = tuple(getattr(f, "file_id", getattr(f, "name", "")) for f in files)
        if st.session_state.get(session_key) == sig:
            return
        csv_bytes, csv_name = process_uploaded_files(uploaded)
        if csv_bytes:
            os.makedirs("data", exist_ok=True)
            with open(FILES[target_key], "wb") as f:
                f.write(csv_bytes)
            if csv_name:
                save_meta(target_key, csv_name)
            st.session_state[session_key] = sig
            st.session_state[msg_key] = f"{success_label} updated from {csv_name or 'uploaded file'}!"
            st.rerun()


def _parse_aliceblue_callback(raw_url_or_code: str):
    """Extract (auth_code, user_id) from a redirected AliceBlue URL or query string."""
    txt = str(raw_url_or_code or "").strip()
    if not txt:
        return "", ""
    if "authCode=" in txt or "authcode=" in txt:
        qs = parse_qs(urlparse(txt).query if "://" in txt else txt.lstrip("?"))
        # Case-insensitive lookup
        q_low = {k.lower(): v for k, v in qs.items()}
        ac = (q_low.get("authcode") or [""])[0].strip()
        uid = (q_low.get("userid") or [""])[0].strip()
        return ac, uid
    return txt, ""


is_client_view = (
    has_secret("UPSTOX_ACCESS_TOKEN")
    or has_secret("ALICEBLUE_USER_SESSION")
    or ((has_secret("ALICEBLUE_APP_KEY") or has_secret("ALICEBLUE_APP_CODE")) and has_secret("ALICEBLUE_API_SECRET"))
    or (has_secret("DEFINEDGE_API_TOKEN") and has_secret("DEFINEDGE_API_SECRET"))
)

if is_client_view:
    if has_secret("DEFINEDGE_API_TOKEN") and has_secret("DEFINEDGE_API_SECRET"):
        api_provider = "Definedge"
        api_token = str(st.secrets["DEFINEDGE_API_TOKEN"]).strip()
        api_secret = str(st.secrets["DEFINEDGE_API_SECRET"]).strip()
        access_token = st.session_state.get("definedge_session_key", "")
        ws_creds = st.session_state.get("definedge_ws_creds", {})
        if not access_token:
            render_header()
            st.info("🔒 Definedge Authentication Required")
            if "definedge_otp_token" not in st.session_state:
                if st.button("Request Login OTP"):
                    otp_token, msg = login_definedge_step1(api_token, api_secret)
                    if otp_token:
                        st.session_state["definedge_otp_token"] = otp_token
                        st.rerun()
                    else:
                        st.error(msg)
            else:
                manual_otp = st.text_input("Enter 6-Digit OTP", max_chars=6)
                c1, c2 = st.columns([1, 4])
                if c1.button("Verify & Login"):
                    session_data, msg = login_definedge_step2(api_token, api_secret, st.session_state["definedge_otp_token"], manual_otp)
                    if session_data:
                        st.session_state["definedge_session_key"] = session_data["api_session_key"]
                        st.session_state["definedge_ws_creds"] = session_data
                        st.rerun()
                    else:
                        st.error(msg)
                if c2.button("Cancel / Resend"):
                    st.session_state.pop("definedge_otp_token", None)
                    st.rerun()
            st.stop()
    elif has_secret("ALICEBLUE_USER_SESSION"):
        api_provider = "AliceBlue"
        access_token = str(st.secrets["ALICEBLUE_USER_SESSION"]).strip()
        ws_creds = {}
    elif (has_secret("ALICEBLUE_APP_KEY") or has_secret("ALICEBLUE_APP_CODE")) and has_secret("ALICEBLUE_API_SECRET"):
        api_provider = "AliceBlue"
        ab_app = str(st.secrets.get("ALICEBLUE_APP_KEY") or st.secrets.get("ALICEBLUE_APP_CODE") or "").strip()
        ab_sec = str(st.secrets["ALICEBLUE_API_SECRET"]).strip()
        access_token = st.session_state.get("aliceblue_user_session", "")
        ws_creds = {}

        # Auto-capture ?authCode=...&userId=... when AliceBlue redirects back here
        qp_low = {k.lower(): v for k, v in st.query_params.items()}
        if not access_token and qp_low.get("authcode") and qp_low.get("userid"):
            sess, msg = login_aliceblue_get_session(qp_low["userid"], qp_low["authcode"], ab_sec)
            st.query_params.clear()
            if sess:
                st.session_state["aliceblue_user_session"] = sess["user_session"]
                st.rerun()
            else:
                st.error(msg)

        if not access_token:
            render_header()
            st.info("🔒 AliceBlue Authentication Required")
            st.link_button("🔗 Login with AliceBlue", get_aliceblue_login_url(ab_app))
            pasted = st.text_input("Or paste Redirect URL (if not redirected back here)", type="password").strip()
            if pasted and st.button("Verify & Login"):
                ac, uid = _parse_aliceblue_callback(pasted)
                sess, msg = login_aliceblue_get_session(uid, ac, ab_sec)
                if sess:
                    st.session_state["aliceblue_user_session"] = sess["user_session"]
                    st.rerun()
                else:
                    st.error(msg)
            st.stop()
    else:
        api_provider = "Upstox"
        access_token = st.secrets.get("UPSTOX_ACCESS_TOKEN", "")
        ws_creds = {}

    use_candles = True
    target_expiry_idx = 0
    auto_refresh = True
    refresh_interval = 30
else:
    with st.sidebar:
        st.title("⚙️ Control Panel")
        creds = load_api_creds()
        if creds.get("aliceblue_session") and not (creds.get("definedge_session_key") or creds.get("upstox_token")):
            default_provider_idx = 2
        elif creds.get("upstox_token") and not creds.get("definedge_session_key"):
            default_provider_idx = 1
        else:
            default_provider_idx = 0
        api_provider = st.radio(
            "API Provider",
            ["Definedge", "Upstox", "AliceBlue"],
            index=default_provider_idx,
            horizontal=True,
        )

        if api_provider == "Upstox":
            saved_tok = creds.get("upstox_token", "")
            access_token = st.text_input("Upstox Access Token", value=saved_tok, type="password")
            ws_creds = {}
            if access_token != saved_tok:
                creds["upstox_token"] = access_token
                save_api_creds(creds)
        elif api_provider == "AliceBlue":
            ws_creds = {}
            saved_ab_app = creds.get("aliceblue_app_code", "")
            saved_ab_sec = creds.get("aliceblue_api_secret", "")
            saved_ab_sess = creds.get("aliceblue_session", "")

            ab_app = st.text_input("AliceBlue App Key", value=saved_ab_app, type="password").strip()
            ab_sec = st.text_input("AliceBlue API Secret", value=saved_ab_sec, type="password").strip()

            if ab_app != saved_ab_app or ab_sec != saved_ab_sec:
                creds.update({
                    "aliceblue_app_code": ab_app,
                    "aliceblue_api_secret": ab_sec,
                    "aliceblue_session": "",
                })
                save_api_creds(creds)
                saved_ab_sess = ""

            access_token = saved_ab_sess

            # Auto-complete login when AliceBlue redirects to http://localhost:8502/?authCode=...&userId=...
            qp_low = {k.lower(): v for k, v in st.query_params.items()}
            if not access_token and ab_app and ab_sec and qp_low.get("authcode") and qp_low.get("userid"):
                with st.spinner("Completing AliceBlue login..."):
                    session_data, msg = login_aliceblue_get_session(qp_low["userid"], qp_low["authcode"], ab_sec)
                st.query_params.clear()
                if session_data:
                    creds["aliceblue_session"] = session_data["user_session"]
                    creds["aliceblue_user_id"] = session_data.get("client_id", qp_low["userid"])
                    save_api_creds(creds)
                    st.success("Connected to AliceBlue!")
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error(msg)

            if ab_app and ab_sec and not access_token:
                st.link_button(
                    "🔗 Login with AliceBlue",
                    get_aliceblue_login_url(ab_app),
                    use_container_width=True,
                )
                pasted = st.text_input(
                    "Redirect URL (only if not auto-redirected)",
                    value="",
                    type="password",
                    placeholder="http://localhost:8502/?authCode=...&userId=...",
                ).strip()
                if pasted and st.button("Verify & Login", use_container_width=True):
                    ac, uid = _parse_aliceblue_callback(pasted)
                    if not (ac and uid):
                        st.error("Paste the full redirect URL containing both authCode and userId.")
                    else:
                        with st.spinner("Verifying AliceBlue session..."):
                            session_data, msg = login_aliceblue_get_session(uid, ac, ab_sec)
                        if session_data:
                            creds["aliceblue_session"] = session_data["user_session"]
                            creds["aliceblue_user_id"] = session_data.get("client_id", uid)
                            save_api_creds(creds)
                            st.success("Connected to AliceBlue!")
                            time.sleep(0.5)
                            st.rerun()
                        else:
                            st.error(msg)
            elif access_token:
                st.success("Connected to AliceBlue ✅")
                if st.button("Logout of AliceBlue", use_container_width=True):
                    creds["aliceblue_session"] = ""
                    save_api_creds(creds)
                    st.rerun()
        else:
            saved_dt = creds.get("definedge_token", "")
            saved_ds = creds.get("definedge_secret", "")
            api_token = st.text_input("Definedge API Token", value=saved_dt, type="password").strip()
            api_secret = st.text_input("Definedge API Secret", value=saved_ds, type="password").strip()
            if api_token != saved_dt or api_secret != saved_ds:
                creds.update({
                    "definedge_token": api_token, "definedge_secret": api_secret,
                    "definedge_session_key": "", "definedge_uid": "",
                    "definedge_actid": "", "definedge_susertoken": "",
                })
                save_api_creds(creds)
                st.session_state.pop("definedge_otp_token", None)

            access_token = creds.get("definedge_session_key", "")
            ws_creds = {
                "uid": creds.get("definedge_uid", ""),
                "actid": creds.get("definedge_actid", ""),
                "susertoken": creds.get("definedge_susertoken", ""),
            }

            if api_token and api_secret and not access_token:
                if "definedge_otp_token" not in st.session_state:
                    if st.button("Send OTP", use_container_width=True):
                        with st.spinner("Requesting OTP..."):
                            otp_token, msg = login_definedge_step1(api_token, api_secret)
                        if otp_token:
                            st.session_state["definedge_otp_token"] = otp_token
                            st.success("OTP Sent!")
                            time.sleep(0.8)
                            st.rerun()
                        else:
                            st.error(msg)
                else:
                    manual_otp = st.text_input("Enter 6-Digit OTP", max_chars=6)
                    b1, b2 = st.columns(2)
                    if b1.button("Verify OTP", use_container_width=True):
                        session_data, msg = login_definedge_step2(
                            api_token, api_secret, st.session_state["definedge_otp_token"], manual_otp
                        )
                        if session_data:
                            creds.update({
                                "definedge_session_key": session_data["api_session_key"],
                                "definedge_uid": session_data.get("uid", ""),
                                "definedge_actid": session_data.get("actid", ""),
                                "definedge_susertoken": session_data.get("susertoken", ""),
                            })
                            save_api_creds(creds)
                            st.session_state.pop("definedge_otp_token", None)
                            st.success("Logged In!")
                            time.sleep(0.8)
                            st.rerun()
                        else:
                            st.error(msg)
                    if b2.button("Resend", use_container_width=True):
                        st.session_state.pop("definedge_otp_token", None)
                        st.rerun()
            elif access_token:
                st.success("Connected to Definedge ✅")
                if st.button("Logout of Definedge", use_container_width=True):
                    creds.update({
                        "definedge_session_key": "", "definedge_uid": "",
                        "definedge_actid": "", "definedge_susertoken": "",
                    })
                    save_api_creds(creds)
                    st.rerun()

        use_candles = st.checkbox(
            "Fetch Intraday Candles (ST / RSI / OBV / RS)",
            value=True,
            help="Fetches OHLCV candles from Upstox/Definedge for full Q-Trend calculations and exact timestamps.",
        )

        st.markdown("---")
        st.header("Data Management")
        if st.button("⚡ Refresh Live Data", use_container_width=True):
            st.session_state["force_refresh_qt"] = True
            st.rerun()

        st.subheader("NSE Instrument JSON")
        if st.button("🔄 Download Latest", use_container_width=True):
            with st.spinner("Downloading NSE.json..."):
                ok, msg = download_nse_json()
            if ok:
                st.session_state["nse_json_checked_date"] = get_ist_now().strftime("%Y-%m-%d")
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)
        meta = load_meta()
        if "NSE_JSON" in meta and os.path.exists(NSE_JSON_PATH):
            st.caption(f"📅 NSE.json: {meta['NSE_JSON']}")

        today_ist = get_ist_now().date()

        saved_expiry_type = st.session_state.get("qt_expiry_type_saved", "Current Month")
        target_expiry_idx = 0 if saved_expiry_type == "Current Month" else 1

        show_options_uploads = st.checkbox(
            "Options",
            value=False,
            key="chk_ctrl_options_uploads",
        )
        if show_options_uploads:
            st.subheader("1. Strike Selection (ATM)")
            expiry_type = st.radio(
                "Expiry",
                ["Current Month", "Next Month"],
                index=target_expiry_idx,
                horizontal=True,
                key="qt_expiry_type",
            )
            st.session_state["qt_expiry_type_saved"] = expiry_type
            target_expiry_idx = 0 if expiry_type == "Current Month" else 1

            sc_d, sc_b = st.columns([1.3, 1.0])
            strike_date = sc_d.date_input("Strike Date", value=today_ist - timedelta(days=1), max_value=today_ist, key="fo_strike_date", label_visibility="collapsed")
            if sc_b.button("📥 Strike", key="fetch_strike_btn", use_container_width=True):
                with st.spinner("Fetching Strike Selection..."):
                    found, raw, label = fetch_single_nse_bhavcopy(strike_date, segment="FO")
                if raw:
                    os.makedirs("data", exist_ok=True)
                    with open(FILES["Strike_Selection"], "wb") as f:
                        f.write(raw)
                    save_meta("Strike_Selection", label)
                    st.success(f"Strike Selection: {label}")
                    st.rerun()
                else:
                    st.error("No F&O Bhavcopy found.")
            _render_manual_upload("Strike_Selection", "Upload Strike Selection (CSV/ZIP)", "fo_strike_up", "Strike Selection")
            meta = load_meta()
            if "Strike_Selection" in meta and os.path.exists(FILES["Strike_Selection"]):
                st.caption(f"📅 Strike Data: {meta['Strike_Selection']}")

            st.subheader("2. Options Bhavcopy (F&O)")
            fo_range = st.date_input(
                "F&O OHLC Date / Range",
                value=(today_ist - timedelta(days=7), today_ist - timedelta(days=1)),
                max_value=today_ist,
                key="fo_range_pick",
            )
            if st.button("📥 Fetch F&O Range", key="fetch_fo_range_btn", use_container_width=True):
                if isinstance(fo_range, (list, tuple)):
                    sd = fo_range[0]
                    ed = fo_range[1] if len(fo_range) > 1 else sd
                else:
                    sd = ed = fo_range
                with st.spinner(f"Fetching F&O Bhavcopy ({sd} to {ed})..."):
                    raw, label, err = fetch_nse_bhavcopy_range(sd, ed, segment="FO")
                if raw:
                    os.makedirs("data", exist_ok=True)
                    with open(FILES["FO_Bhavcopy"], "wb") as f:
                        f.write(raw)
                    save_meta("FO_Bhavcopy", label)
                    st.success(f"F&O Data: {label}")
                    st.rerun()
                else:
                    st.error(err)
            _render_manual_upload("FO_Bhavcopy", "Upload F&O Bhavcopy (CSV/ZIP)", "fo_bhav_up", "F&O Bhavcopy", accept_multiple=True)
            meta = load_meta()
            if "FO_Bhavcopy" in meta and os.path.exists(FILES["FO_Bhavcopy"]):
                st.caption(f"📅 F&O Data: {meta['FO_Bhavcopy']}")

        show_spot_uploads = st.checkbox(
            "Spot",
            value=False,
            key="chk_ctrl_spot_uploads",
        )
        if show_spot_uploads:
            st.subheader("1. Equity (CM) Bhavcopy")
            cm_d, cm_b = st.columns([1.3, 1.0])
            cm_date = cm_d.date_input("CM Date", value=today_ist - timedelta(days=1), max_value=today_ist, key="cm_pick_date", label_visibility="collapsed")
            if cm_b.button("📥 Fetch", key="fetch_cm_btn", use_container_width=True):
                with st.spinner("Fetching NSE CM Bhavcopy..."):
                    found, raw, label = fetch_single_nse_bhavcopy(cm_date, segment="CM")
                if raw:
                    os.makedirs("data", exist_ok=True)
                    with open(FILES["CM_Bhavcopy"], "wb") as f:
                        f.write(raw)
                    save_meta("CM_Bhavcopy", label)
                    st.success(f"CM Bhavcopy loaded: {label}")
                    st.rerun()
                else:
                    st.error("No CM Bhavcopy found.")
            _render_manual_upload("CM_Bhavcopy", "Upload NSE CM Bhavcopy (CSV/ZIP)", "cm_up", "CM Bhavcopy", accept_multiple=True)
            meta = load_meta()
            if "CM_Bhavcopy" in meta and os.path.exists(FILES["CM_Bhavcopy"]):
                st.caption(f"📅 CM Data: {meta['CM_Bhavcopy']}")

        st.markdown("---")
        st.header("Auto Refresh")
        auto_refresh = st.checkbox("Enable Auto-Refresh", value=True)
        refresh_interval = st.slider("Refresh Interval (sec)", min_value=15, max_value=180, value=60)


# =====================================================================
# MAIN DASHBOARD
# =====================================================================
ensure_fresh_nse_json()
eq_df, idx_df, fo_json_df = load_nse_instruments()

if eq_df.empty and idx_df.empty and fo_json_df.empty:
    render_header(provider=api_provider, is_live=bool(access_token))
    st.error("Critical Error: NSE.json could not be loaded. Click 'Download Latest' in the sidebar.")
    st.stop()

run_every = refresh_interval if auto_refresh else None
force_refresh = st.session_state.pop("force_refresh_qt", False)
st.session_state["_outer_ran_eq"] = True
st.session_state["_outer_ran_fo"] = True
st.session_state["_outer_ran_he"] = True

pre_sf = st.session_state.get("qt_filters", dict(DEFAULT_FILTERS))
bench_inst = resolve_benchmark_instrument(idx_df)
max_bd = max(int(pre_sf["cr_back_days"]), int(pre_sf["st_cr_back_days"]))
df_bench_scan = (
    _ensure_benchmark_candles(
        bench_inst, api_provider, access_token,
        scan_tf=pre_sf["scan_tf"], bo_period=pre_sf["bo_period"],
        max_back_days=max_bd, force_fetch=force_refresh,
    )
    if (use_candles and access_token)
    else None
)

# Resolve active expiry pill for top header bar (cached, near-instant)
header_target_exp = None
strike_file_hdr = FILES["Strike_Selection"] if os.path.exists(FILES["Strike_Selection"]) else None
if not fo_json_df.empty and os.path.exists(FILES["FO_Bhavcopy"]):
    _, header_target_exp, _ = process_fo_bhavcopy(
        FILES["FO_Bhavcopy"], fo_json_df,
        target_expiry_index=target_expiry_idx,
        strike_bhav_file=strike_file_hdr,
        prev_bhav_file=None,
        bo_mode=pre_sf["bo_period"],
    )

render_header(
    provider=api_provider,
    is_live=bool(access_token),
    bench_ok=bool(df_bench_scan is not None and not df_bench_scan.empty),
    target_exp=header_target_exp,
)

# =====================================================================
# HawkEye (CE | SPOT | PE) Triple-Chart View
# =====================================================================
def _render_hawkeye_table(
    rows_data: List[Dict[str, Any]],
    sf: Dict[str, Any],
    df_bench_live: Optional[pd.DataFrame],
    ce_pe_candles: Dict[str, pd.DataFrame],
    spot_candles: Dict[str, pd.DataFrame],
) -> None:
    if not rows_data:
        st.info("No matching CE / SPOT / PE rows for the current filters.")
        return

    t = THEME
    is_dark = (THEME_MODE == "dark")
    hdr_bg = "#1e293b" if is_dark else "#f8fafc"
    row_hover = "rgba(148,163,184,0.12)" if is_dark else "rgba(15,23,42,0.04)"
    ce_hdr_bg = "rgba(22,163,74,0.16)" if is_dark else "rgba(22,163,74,0.10)"
    sp_hdr_bg = "rgba(56,189,248,0.16)" if is_dark else "rgba(37,99,235,0.09)"
    pe_hdr_bg = "rgba(220,38,38,0.16)" if is_dark else "rgba(220,38,38,0.10)"
    green_bg, red_bg = t["green_bg"], t["red_bg"]
    kpi_g, kpi_r = t["kpi_green"], t["kpi_red"]
    scan_lbl = str(sf.get("scan_tf", "5"))
    hc_bars = int(sf.get("hc_bars", 65))

    b_ts_ns: Optional[np.ndarray] = None
    b_close: Optional[np.ndarray] = None
    b_sig = (0, 0.0)
    if df_bench_live is not None and not df_bench_live.empty:
        b_sig = (
            int(df_bench_live["timestamp"].iloc[-1].timestamp()),
            round(float(df_bench_live["close"].iloc[-1]), 2),
        )
        b_ts_ns = _ts_to_epoch_ns(df_bench_live["timestamp"])
        b_close = df_bench_live["close"].to_numpy(dtype=float)

    hc_cache = st.session_state.setdefault("_hc_cache", {})
    if len(hc_cache) > 3000:
        hc_cache.clear()
    _now_ist_he = get_ist_now()

    show_mini_tbl = bool(sf.get("hc_show_mini_tbl", False))
    htf_lbl = str(sf.get("htf_tf", "15"))
    diff_mult = "1" if str(sf.get("st_diff_mult", "3")) == "1" else "3"
    diff_src_key = "st1_diff_pct" if diff_mult == "1" else "st3_diff_pct"
    diff_lbl_txt = f"Diff ST({diff_mult})"
    can_res_htf = (
        scan_lbl != "D" and htf_lbl != "D"
        and int(htf_lbl) >= int(scan_lbl) and (int(htf_lbl) % int(scan_lbl) == 0)
    )
    b_htf_ts: Optional[np.ndarray] = None
    b_htf_c: Optional[np.ndarray] = None
    b_htf_sig = (0, 0.0)
    m_cache = st.session_state.setdefault("_vt_htf_metrics_cache", {})
    if show_mini_tbl and can_res_htf and df_bench_live is not None and not df_bench_live.empty:
        df_bh = df_bench_live if htf_lbl == scan_lbl else fast_resample_ohlcv(df_bench_live, htf_lbl)
        if df_bh is not None and not df_bh.empty:
            b_htf_sig = (
                int(df_bh["timestamp"].iloc[-1].timestamp()),
                round(float(df_bh["close"].iloc[-1]), 2),
            )
            b_htf_ts = _ts_to_epoch_ns(df_bh["timestamp"])
            b_htf_c = df_bh["close"].to_numpy(dtype=float)

    def _build_htf_mini(df_c: Optional[pd.DataFrame], ck: str, live_p: Optional[float]):
        if not show_mini_tbl or not can_res_htf or df_c is None or df_c.empty:
            return None
        s_len = len(df_c)
        s_ts = int(df_c["timestamp"].iloc[-1].timestamp())
        s_cl = round(float(df_c["close"].iloc[-1]), 2)
        m_sig = ("he_hm", ck, scan_lbl, htf_lbl, s_len, s_ts, s_cl, b_htf_sig)
        hm = m_cache.get(m_sig)
        if hm is None:
            df_h = df_c if htf_lbl == scan_lbl else fast_resample_ohlcv(df_c, htf_lbl)
            hm = compute_vt_metrics_fast(df_h, b_htf_ts, b_htf_c)
            m_cache[m_sig] = hm
        if not hm.get("ok"):
            return None
        st_v_key = "st1_val" if diff_mult == "1" else "st3_val"
        st_v = hm.get(st_v_key, np.nan)
        lp_ok = live_p is not None and not (isinstance(live_p, float) and np.isnan(live_p)) and float(live_p) > 0
        if lp_ok and st_v is not None and not (isinstance(st_v, float) and np.isnan(st_v)) and float(st_v) != 0:
            dv = round(((float(live_p) - float(st_v)) / float(st_v)) * 100.0, 2)
        else:
            dv = hm.get(diff_src_key, np.nan)
        d_ok = dv is not None and not (isinstance(dv, float) and np.isnan(dv))
        return {
            "st": str(hm.get("st_text", "—")),
            "stS": int(hm.get("st_state", 0)),
            "rsi": str(hm.get("rsi_text", "—")),
            "rsiB": bool(hm.get("rsi_bull", False)),
            "obv": str(hm.get("obv_text", "—")),
            "obvB": bool(hm.get("obv_bull", False)),
            "rs": str(hm.get("rs_text", "—")),
            "rsB": bool(hm.get("rs_bull", False)),
            "diff": f"{float(dv):+.2f}%" if d_ok else "—",
            "diffS": (1 if float(dv) > 0 else (-1 if float(dv) < 0 else 0)) if d_ok else 0,
        }

    def _build_one(df_c: Optional[pd.DataFrame], ck: str, live_p: Optional[float]):
        if df_c is None or df_c.empty:
            return None
        s_len = len(df_c)
        s_ts = int(df_c["timestamp"].iloc[-1].timestamp())
        s_cl = round(float(df_c["close"].iloc[-1]), 2)
        lp_r = round(float(live_p), 2) if (live_p is not None and live_p > 0) else 0.0
        key = ("he", ck, scan_lbl, s_len, s_ts, s_cl, lp_r, b_sig, hc_bars)
        if key in hc_cache:
            return hc_cache[key]
        res = build_hover_chart_data(df_c, b_ts_ns, b_close, tf_label=scan_lbl, max_bars=hc_bars, live_ltp=live_p, now_ist=_now_ist_he)
        hc_cache[key] = res
        return res

    def _fmt_num(v: Any, dec: int = 2) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{float(v):.{dec}f}"

    def _fmt_pct(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{float(v):+.2f}%"

    def _pct_style(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        fv = float(v)
        if fv > 0:
            return f' style="color:{kpi_g};"'
        if fv < 0:
            return f' style="color:{kpi_r};"'
        return ""

    def _sort_num(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return str(float(v))

    def _esc(s: Any) -> str:
        return html_lib.escape(str(s), quote=True)

    show_tv = bool(sf.get("he_chk_tv", False))
    show_tp = bool(sf.get("he_chk_tp", False))
    show_brk = bool(sf.get("he_chk_broker", False))
    n_sc = int(show_tv) + int(show_tp) + int(show_brk)
    g_span = 3 + n_sc

    charts_payload: Dict[str, Dict[str, Any]] = {}
    meta_payload: Dict[str, Dict[str, Any]] = {}
    body_rows: List[str] = []

    def _sc_tds(tv_v: str, tp_v: str, brk_v: str, add_div: bool) -> str:
        out = []
        active_cols = []
        if show_tv:
            active_cols.append(("tv", tv_v))
        if show_tp:
            active_cols.append(("tp", tp_v))
        if show_brk:
            active_cols.append(("brk", brk_v))
        for ci, (kind, val) in enumerate(active_cols):
            is_last = (ci == len(active_cols) - 1)
            div_cls = " td-div" if (add_div and is_last) else ""
            s_val = str(val or "").strip()
            disp_v = _esc(s_val) if s_val else "—"
            if kind == "tv":
                tv_clean = s_val.rstrip(",").strip()
                tv_attr = f' data-tv="{_esc(tv_clean)}"' if tv_clean else ""
                out.append(f'<td class="td-tv{div_cls}" data-val="{_esc(s_val)}"{tv_attr} title="Right-click for TradingView options">{disp_v}</td>')
            else:
                out.append(f'<td class="{div_cls.strip()}" data-val="{_esc(s_val)}">{disp_v}</td>')
        return "".join(out)

    for idx, r in enumerate(rows_data, start=1):
        rid = str(idx - 1)
        sym = str(r["sym"])
        ce_k = str(r.get("ce_key") or "")
        pe_k = str(r.get("pe_key") or "")
        ce_strk = r.get("ce_strike")
        pe_strk = r.get("pe_strike")
        ce_ltp = r.get("ce_ltp")
        ce_pct = r.get("ce_pct")
        sp_ltp = r.get("sp_ltp")
        sp_pct = r.get("sp_pct")
        pe_ltp = r.get("pe_ltp")
        pe_pct = r.get("pe_pct")

        ce_strk_lbl = f"{float(ce_strk):g}" if (ce_strk is not None and not (isinstance(ce_strk, float) and np.isnan(ce_strk))) else "—"
        pe_strk_lbl = f"{float(pe_strk):g}" if (pe_strk is not None and not (isinstance(pe_strk, float) and np.isnan(pe_strk))) else "—"

        df_ce_c = ce_pe_candles.get(ce_k) if ce_k else None
        df_sp_c = spot_candles.get(sym)
        df_pe_c = ce_pe_candles.get(pe_k) if pe_k else None
        ce_lp_f = float(ce_ltp) if (ce_ltp is not None and not np.isnan(ce_ltp)) else None
        sp_lp_f = float(sp_ltp) if (sp_ltp is not None and not np.isnan(sp_ltp)) else None
        pe_lp_f = float(pe_ltp) if (pe_ltp is not None and not np.isnan(pe_ltp)) else None

        c_ce = _build_one(df_ce_c, f"CE:{ce_k}", ce_lp_f)
        c_sp = _build_one(df_sp_c, f"SP:{sym}", sp_lp_f)
        c_pe = _build_one(df_pe_c, f"PE:{pe_k}", pe_lp_f)

        charts_payload[rid] = {"ce": c_ce, "sp": c_sp, "pe": c_pe}
        meta_payload[rid] = {
            "sym": sym,
            "ceLbl": f"{sym} {ce_strk_lbl} CE" if ce_strk_lbl != "—" else f"{sym} CE",
            "spLbl": f"{sym} SPOT",
            "peLbl": f"{sym} {pe_strk_lbl} PE" if pe_strk_lbl != "—" else f"{sym} PE",
            "ceHtf": _build_htf_mini(df_ce_c, f"CE:{ce_k}", ce_lp_f),
            "spHtf": _build_htf_mini(df_sp_c, f"SP:{sym}", sp_lp_f),
            "peHtf": _build_htf_mini(df_pe_c, f"PE:{pe_k}", pe_lp_f),
            "cePct": _fmt_pct(ce_pct),
            "cePctPos": bool(ce_pct is not None and not np.isnan(ce_pct) and float(ce_pct) >= 0),
            "spPct": _fmt_pct(sp_pct),
            "spPctPos": bool(sp_pct is not None and not np.isnan(sp_pct) and float(sp_pct) >= 0),
            "pePct": _fmt_pct(pe_pct),
            "pePctPos": bool(pe_pct is not None and not np.isnan(pe_pct) and float(pe_pct) >= 0),
        }

        end_div = " td-div" if n_sc == 0 else ""
        ce_sc_html = _sc_tds(r.get("ce_tv", ""), r.get("ce_tp", ""), r.get("ce_brk", ""), add_div=True)
        sp_sc_html = _sc_tds(r.get("sp_tv", ""), r.get("sp_tp", ""), r.get("sp_brk", ""), add_div=True)
        pe_sc_html = _sc_tds(r.get("pe_tv", ""), r.get("pe_tp", ""), r.get("pe_brk", ""), add_div=False)

        body_rows.append(
            f'<tr data-rid="{rid}">'
            f'<td class="td-sr" data-val="{idx}">{idx}</td>'
            f'<td class="td-num td-hover" data-rid="{rid}" data-mode="ce" data-val="{_sort_num(ce_strk)}"><span class="sym-hover">{_esc(ce_strk_lbl)}</span></td>'
            f'<td class="td-num" data-val="{_sort_num(ce_ltp)}">{_fmt_num(ce_ltp)}</td>'
            f'<td class="td-num{end_div}"{_pct_style(ce_pct)} data-val="{_sort_num(ce_pct)}">{_fmt_pct(ce_pct)}</td>'
            f'{ce_sc_html}'
            f'<td class="td-sym td-hover" data-rid="{rid}" data-mode="all" data-val="{_esc(sym)}"><span class="sym-hover">{_esc(sym)}</span></td>'
            f'<td class="td-num" data-val="{_sort_num(sp_ltp)}">{_fmt_num(sp_ltp)}</td>'
            f'<td class="td-num{end_div}"{_pct_style(sp_pct)} data-val="{_sort_num(sp_pct)}">{_fmt_pct(sp_pct)}</td>'
            f'{sp_sc_html}'
            f'<td class="td-num td-hover" data-rid="{rid}" data-mode="pe" data-val="{_sort_num(pe_strk)}"><span class="sym-hover">{_esc(pe_strk_lbl)}</span></td>'
            f'<td class="td-num" data-val="{_sort_num(pe_ltp)}">{_fmt_num(pe_ltp)}</td>'
            f'<td class="td-num"{_pct_style(pe_pct)} data-val="{_sort_num(pe_pct)}">{_fmt_pct(pe_pct)}</td>'
            f'{pe_sc_html}'
            f'</tr>'
        )

    sub_ths: List[str] = []
    _col_i = 1
    def _add_sub(label: str, dtype: str, extra_cls: str = "", style_s: str = "") -> None:
        nonlocal _col_i
        cls_a = f' class="{extra_cls.strip()}"' if extra_cls.strip() else ""
        st_a = f' style="{style_s}"' if style_s else ""
        sub_ths.append(f'<th data-col="{_col_i}" data-type="{dtype}"{cls_a}{st_a}>{label}</th>')
        _col_i += 1
    def _add_sc_ths(add_div: bool) -> None:
        sc_lbls = []
        if show_tv:
            sc_lbls.append("TV Scrip")
        if show_tp:
            sc_lbls.append("TP Scrip")
        if show_brk:
            sc_lbls.append("Broker Scrip")
        for si, sl in enumerate(sc_lbls):
            _add_sub(sl, "str", "th-div" if (add_div and si == len(sc_lbls) - 1) else "")
    _add_sub("Strike", "num")
    _add_sub("LTP", "num")
    _add_sub("% CHG", "num", "th-div" if n_sc == 0 else "")
    _add_sc_ths(True)
    _add_sub("Symbol", "str", "", "text-align:left;")
    _add_sub("LTP", "num")
    _add_sub("% CHG", "num", "th-div" if n_sc == 0 else "")
    _add_sc_ths(True)
    _add_sub("Strike", "num")
    _add_sub("LTP", "num")
    _add_sub("% CHG", "num")
    _add_sc_ths(False)
    sub_hdr_html = "".join(sub_ths)

    tbl_max_h = min(760, max(320, 74 + len(rows_data) * 33))
    iframe_h = min(880, max(610, 86 + len(rows_data) * 33))
    charts_json = json.dumps(charts_payload, separators=(",", ":")).replace("</", "<\\/")
    meta_json = json.dumps(meta_payload, separators=(",", ":")).replace("</", "<\\/")
    hc_cfg_json = json.dumps({
        "showCloud": bool(sf.get("hc_show_cloud", False)),
        "showMiniTbl": show_mini_tbl,
        "showRsi": bool(sf.get("hc_show_rsi", True)),
        "showObv": bool(sf.get("hc_show_obv", True)),
        "showRs": bool(sf.get("hc_show_rs", True)),
        "showPriceLine": bool(sf.get("hc_show_price_line", True)),
        "chartW": int(sf.get("hc_width", 440)),
        "dark": is_dark,
        "scanTf": scan_lbl,
        "htfTf": htf_lbl,
        "diffMult": diff_mult,
        "diffLabel": diff_lbl_txt,
        "gBg": green_bg,
        "rBg": red_bg,
        "grBg": t["gray_bg"],
    })

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0;
    background: transparent;
    color: {t['text']};
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    font-size: 13px;
  }}
  .wrap {{
    width: 100%;
    max-height: {tbl_max_h}px;
    overflow: auto;
    border: 1px solid {t['border']};
    border-radius: 10px;
    background: {t['surface']};
  }}
  table.he {{
    width: 100%;
    border-collapse: collapse;
    table-layout: auto;
  }}
  table.he thead tr.grp th {{
    position: sticky;
    top: 0;
    z-index: 6;
    font-size: 11.5px;
    font-weight: 800;
    letter-spacing: 0.3px;
    padding: 6px 10px;
    border-bottom: 1px solid {t['border']};
    border-right: 1px solid {t['border']};
    text-align: center;
    white-space: nowrap;
  }}
  table.he thead tr.sub th {{
    position: sticky;
    top: 28px;
    z-index: 5;
    background: {hdr_bg};
    color: {t['text']};
    font-weight: 700;
    font-size: 11.5px;
    padding: 6px 9px;
    border-bottom: 1px solid {t['border']};
    border-right: 1px solid {t['border']};
    text-align: center;
    white-space: nowrap;
    cursor: pointer;
    user-select: none;
  }}
  table.he thead th:last-child, table.he tbody td:last-child {{ border-right: none; }}
  table.he thead tr.grp th.g-ce {{ background: {ce_hdr_bg}; color: {kpi_g}; }}
  table.he thead tr.grp th.g-sp {{ background: {sp_hdr_bg}; color: {t['text']}; }}
  table.he thead tr.grp th.g-pe {{ background: {pe_hdr_bg}; color: {kpi_r}; }}
  table.he tbody td {{
    padding: 5px 9px;
    border-bottom: 1px solid {t['border']};
    border-right: 1px solid {t['border']};
    font-weight: 600;
    font-size: 12.5px;
    white-space: nowrap;
    height: 31px;
    cursor: default;
    user-select: none;
    -webkit-user-select: none;
  }}
  table.he tbody td.td-hover {{ cursor: pointer; }}
  table.he tbody td.cell-sel {{
    box-shadow: inset 0 0 0 9999px {"rgba(56, 189, 248, 0.24)" if is_dark else "rgba(37, 99, 235, 0.16)"} !important;
  }}
  table.he tbody td.cell-anchor {{
    outline: 2px solid {"#38bdf8" if is_dark else "#2563eb"};
    outline-offset: -2px;
  }}
  #he-copy-toast {{
    position: fixed;
    bottom: 12px;
    right: 14px;
    z-index: 10060;
    display: none;
    background: {"#0ea5e9" if is_dark else "#1d4ed8"};
    color: #ffffff;
    font-size: 11.5px;
    font-weight: 700;
    padding: 5px 10px;
    border-radius: 6px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.22);
    pointer-events: none;
  }}
  table.he tbody td.td-div {{
    border-right: 1px solid {t['border']};
  }}
  table.he thead th.th-div {{
    border-right: 1px solid {t['border']};
  }}
  table.he tbody tr:last-child td {{ border-bottom: none; }}
  table.he tbody tr:hover td {{ box-shadow: inset 0 0 0 9999px {row_hover}; }}
  table.he tbody td.td-sr {{ text-align: center; opacity: 0.6; font-size: 11.5px; width: 38px; font-variant-numeric: tabular-nums; }}
  table.he tbody td.td-num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  table.he tbody td.td-sym {{ text-align: left; font-weight: 800; }}
  .sym-hover {{
    border-bottom: 1px dotted rgba(100,116,139,0.55);
    padding-bottom: 1px;
  }}
  th.sort-asc::after {{ content: " ▲"; font-size: 10px; opacity: 0.7; }}
  th.sort-desc::after {{ content: " ▼"; font-size: 10px; opacity: 0.7; }}
  table.he tbody td.td-tv {{ cursor: context-menu; }}
  #he-ctx-menu {{
    position: fixed;
    display: none;
    z-index: 10050;
    min-width: 196px;
    background: {"#0f172a" if is_dark else "#ffffff"};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-radius: 8px;
    box-shadow: {"0 14px 36px rgba(0,0,0,0.55)" if is_dark else "0 12px 32px rgba(15,23,42,0.18)"};
    padding: 5px;
    font-size: 12px;
  }}
  #he-ctx-menu .ctx-hdr {{
    padding: 4px 8px 6px;
    margin-bottom: 3px;
    border-bottom: 1px solid {t['border']};
    font-weight: 800;
    font-size: 11px;
    opacity: 0.8;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  #he-ctx-menu a, #he-ctx-menu button {{
    display: flex;
    align-items: center;
    gap: 7px;
    width: 100%;
    padding: 6px 8px;
    border: none;
    border-radius: 5px;
    background: transparent;
    color: {t['text']};
    text-decoration: none;
    font-family: inherit;
    font-size: 12px;
    font-weight: 600;
    text-align: left;
    cursor: pointer;
  }}
  #he-ctx-menu a:hover, #he-ctx-menu button:hover {{
    background: {"rgba(56,189,248,0.18)" if is_dark else "rgba(37,99,235,0.10)"};
  }}
  #he-popup {{
    position: fixed;
    display: none;
    z-index: 9999;
    padding: 4px;
    border-radius: 8px;
    background: {"#0f172a" if is_dark else "#ffffff"};
    border: 1px solid {"#334155" if is_dark else "#cbd5e1"};
    box-shadow: {"0 16px 40px rgba(0,0,0,0.6)" if is_dark else "0 14px 36px rgba(15,23,42,0.22)"};
    pointer-events: none;
    overflow: hidden;
  }}
  .he-row {{
    display: flex;
    flex-direction: row;
    align-items: stretch;
    gap: 0;
  }}
  .he-panel {{
    position: relative;
    line-height: 0;
  }}
  .he-panel + .he-panel {{
    border-left: 1px solid {"#334155" if is_dark else "#cbd5e1"};
  }}
  .he-empty {{
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 14px;
    font-size: 11px;
    font-weight: 600;
    line-height: 1.4;
    color: {"#94a3b8" if is_dark else "#475569"};
  }}
  .he-mini-wrap {{
    position: absolute;
    pointer-events: none;
    z-index: 3;
    background: {"rgba(15,23,42,0.72)" if is_dark else "rgba(255,255,255,0.65)"};
    border: 1px solid #ffffff;
    border-radius: 2px;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(0,0,0,0.14);
    line-height: 1.15;
  }}
  table.he-mini {{
    border-collapse: collapse;
    font-size: 7.5px;
    color: {"#f1f5f9" if is_dark else "#000000"};
    white-space: nowrap;
  }}
  table.he-mini th {{
    background: rgba(0, 0, 0, 0.70);
    color: #ffffff;
    font-weight: 700;
    padding: 1px 3.5px;
    border-right: 1px solid #ffffff;
    border-bottom: 1px solid #ffffff;
    text-align: center;
  }}
  table.he-mini th:last-child {{ border-right: none; }}
  table.he-mini td {{
    padding: 1px 3.5px;
    font-weight: 700;
    border-top: 1px solid #ffffff;
    border-right: 1px solid #ffffff;
    text-align: center;
  }}
  table.he-mini td:last-child {{ border-right: none; }}
  table.he-mini td.he-ml {{
    text-align: left;
    background: {"rgba(15,23,42,0.60)" if is_dark else "rgba(255,255,255,0.50)"};
    color: {"#e2e8f0" if is_dark else "#000000"};
    font-weight: 600;
  }}
</style>
</head>
<body>
<div class="wrap">
  <table class="he" id="hetbl">
    <thead>
      <tr class="grp">
        <th rowspan="2" style="background:{hdr_bg};cursor:pointer;" data-col="0" data-type="num">Sr.</th>
        <th colspan="{g_span}" class="g-ce th-div">📈 CE (Calls)</th>
        <th colspan="{g_span}" class="g-sp th-div">🏢 SPOT (Equity)</th>
        <th colspan="{g_span}" class="g-pe">📉 PE (Puts)</th>
      </tr>
      <tr class="sub">
        {sub_hdr_html}
      </tr>
    </thead>
    <tbody>{"".join(body_rows)}</tbody>
  </table>
</div>
<div id="he-popup"></div>
<div id="he-ctx-menu"></div>
<div id="he-copy-toast"></div>
<script>
(function() {{
  const CHARTS = {charts_json};
  const META = {meta_json};
  const HC = {hc_cfg_json};
  const popup = document.getElementById("he-popup");
  const tbl = document.getElementById("hetbl");
  const tbody = tbl.querySelector("tbody");

  function esc(s) {{
    return String(s).replace(/[&<>"']/g, function(c) {{
      return {{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c];
    }});
  }}
  function fmtPx(v) {{
    if (v === null || v === undefined || isNaN(v)) return "";
    return Math.abs(v) >= 10000 ? v.toFixed(1) : v.toFixed(2);
  }}
  function fmtCompact(v) {{
    if (v === null || v === undefined || isNaN(v)) return "0";
    const av = Math.abs(v), pf = v < 0 ? "-" : "";
    if (av >= 1e9) return pf + (av / 1e9).toFixed(2) + "B";
    if (av >= 1e6) return pf + (av / 1e6).toFixed(2) + "M";
    if (av >= 1e3) return pf + (av / 1e3).toFixed(1) + "K";
    return pf + av.toFixed(0);
  }}
  function fmtRs(v) {{
    if (v === null || v === undefined || isNaN(v)) return "";
    return Math.abs(v) >= 0.05 ? v.toFixed(2) : v.toFixed(3);
  }}
  function placePills(items, yMin, yMax, pillH) {{
    const arr = items.filter(function(it) {{ return it && isFinite(it.y); }}).map(function(it) {{
      return {{ y: Math.max(yMin, Math.min(yMax, it.y)), adjY: Math.max(yMin, Math.min(yMax, it.y)), bg: it.bg, fg: it.fg || "#fff", txt: it.txt }};
    }});
    arr.sort(function(a, b) {{ return a.adjY - b.adjY; }});
    for (let i = 1; i < arr.length; i++) {{
      if (arr[i].adjY - arr[i - 1].adjY < pillH + 1) arr[i].adjY = arr[i - 1].adjY + pillH + 1;
    }}
    if (arr.length && arr[arr.length - 1].adjY > yMax) {{
      const shift = arr[arr.length - 1].adjY - yMax;
      for (let i = arr.length - 1; i >= 0; i--) {{
        arr[i].adjY = Math.max(yMin, arr[i].adjY - shift);
        if (i < arr.length - 1 && arr[i + 1].adjY - arr[i].adjY < pillH + 1) arr[i].adjY = Math.max(yMin, arr[i + 1].adjY - (pillH + 1));
      }}
    }}
    return arr;
  }}

  function renderHeMini(c, ht, hdrH) {{
    if (!c || !c.bars || !c.bars.length) return "";
    const lastC = c.bars[c.bars.length - 1][5];
    const stBull = (c.d1 === -1 && c.d3 === -1);
    const stBear = (c.d1 === 1 && c.d3 === 1);
    const chStTxt = c.d3 === -1 ? "Bull" : "Bear";
    const chStBg = stBull ? HC.gBg : (stBear ? HC.rBg : HC.grBg);
    const rsiB = c.rsi > 50;
    const chRsiTxt = (rsiB ? "Bull (" : "Bear (") + c.rsi.toFixed(1) + ")";
    const chObvTxt = c.hv ? ((c.bars[c.bars.length - 1][11] > c.bars[c.bars.length - 1][12] ? "Bull (" : "Bear (") + c.obv_t + ")") : "—";
    const chObvBg = c.hv ? ((c.bars[c.bars.length - 1][11] > c.bars[c.bars.length - 1][12]) ? HC.gBg : HC.rBg) : HC.grBg;
    const rsB = c.rs > c.rs50;
    const chRsTxt = (rsB ? "Bull (" : "Bear (") + c.rs.toFixed(4) + ")";
    const refSt = HC.diffMult === "1" ? c.s1 : c.s3;
    let chDiffTxt = "—", chDiffBg = HC.grBg;
    if (refSt !== null && refSt !== 0 && isFinite(refSt)) {{
      const dv = ((lastC - refSt) / refSt) * 100;
      chDiffTxt = (dv >= 0 ? "+" : "") + dv.toFixed(2) + "%";
      chDiffBg = dv > 0 ? HC.gBg : (dv < 0 ? HC.rBg : HC.grBg);
    }}
    const hOk = !!ht;
    const hStBg = hOk ? (ht.stS === 1 ? HC.gBg : (ht.stS === -1 ? HC.rBg : HC.grBg)) : HC.grBg;
    const hRsiBg = hOk ? (ht.rsiB ? HC.gBg : HC.rBg) : HC.grBg;
    const hObvBg = hOk ? (ht.obvB ? HC.gBg : HC.rBg) : HC.grBg;
    const hRsBg = hOk ? (ht.rsB ? HC.gBg : HC.rBg) : HC.grBg;
    const hDiffBg = hOk ? (ht.diffS === 1 ? HC.gBg : (ht.diffS === -1 ? HC.rBg : HC.grBg)) : HC.grBg;
    return '<div class="he-mini-wrap" style="left:6px;top:' + (hdrH + 3) + 'px;">' +
      '<table class="he-mini">' +
      '<thead><tr><th>Metric</th><th>' + esc(HC.scanTf) + '</th><th>HTF ' + esc(HC.htfTf) + '</th></tr></thead>' +
      '<tbody>' +
        '<tr><td class="he-ml">ST</td><td style="background:' + chStBg + ';">' + chStTxt + '</td><td style="background:' + hStBg + ';">' + esc(hOk ? ht.st : "—") + '</td></tr>' +
        '<tr><td class="he-ml">RSI</td><td style="background:' + (rsiB ? HC.gBg : HC.rBg) + ';">' + esc(chRsiTxt) + '</td><td style="background:' + hRsiBg + ';">' + esc(hOk ? ht.rsi : "—") + '</td></tr>' +
        '<tr><td class="he-ml">OBV</td><td style="background:' + chObvBg + ';">' + esc(chObvTxt) + '</td><td style="background:' + hObvBg + ';">' + esc(hOk ? ht.obv : "—") + '</td></tr>' +
        '<tr><td class="he-ml">RS</td><td style="background:' + (rsB ? HC.gBg : HC.rBg) + ';">' + esc(chRsTxt) + '</td><td style="background:' + hRsBg + ';">' + esc(hOk ? ht.rs : "—") + '</td></tr>' +
        '<tr><td class="he-ml">' + esc(HC.diffLabel) + '</td><td style="background:' + chDiffBg + ';">' + esc(chDiffTxt) + '</td><td style="background:' + hDiffBg + ';">' + esc(hOk ? ht.diff : "—") + '</td></tr>' +
      '</tbody></table></div>';
  }}

  function renderPanel(c, label, pctStr, pctPos, accentBg, pw, showMini, htInfo) {{
    const D = HC.dark;
    const bg = D ? "#0f172a" : "#ffffff";
    const grid = D ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.065)";
    const divCol = D ? "#334155" : "#cbd5e1";
    const txtMain = D ? "#e2e8f0" : "#0f172a";
    const txtMut = D ? "#94a3b8" : "#475569";
    const dayCol = D ? "rgba(96,165,250,0.45)" : "rgba(37,99,235,0.48)";
    const bullFill = D ? "#0f172a" : "#ffffff";
    const bullEdge = D ? "#cbd5e1" : "#1e293b";
    const bearFill = D ? "#94a3b8" : "#334155";
    const stUp = D ? "rgba(34,197,94,0.78)" : "rgba(0,128,0,0.70)";
    const stDn = D ? "rgba(220,38,38,0.82)" : "rgba(128,0,0,0.70)";
    const stUpSolid = D ? "#22c55e" : "#008000";
    const stDnSolid = D ? "#b91c1c" : "#800000";
    const ltpCol = D ? "#e2e8f0" : "#0f172a";
    const ltpFg = D ? "#0f172a" : "#ffffff";
    const rsiCol = D ? "#a78bfa" : "#7c3aed";
    const obvCol = D ? "#f87171" : "#ef4444";
    const obvSmaCol = D ? "#38bdf8" : "#0ea5e9";
    const rsCol = D ? "#94a3b8" : "#64748b";
    const rsSmaCol = D ? "#60a5fa" : "#2563eb";

    const lowerPanes = [];
    if (HC.showRsi) lowerPanes.push("rsi");
    if (HC.showObv) lowerPanes.push("obv");
    if (HC.showRs) lowerPanes.push("rs");
    const hdrH = 38;
    const axW = pw < 300 ? 48 : 54;
    const xH = 16;
    const lpH = 48;
    const gapH = 2;
    const priceH = lowerPanes.length === 3 ? 215 : (lowerPanes.length === 2 ? 255 : (lowerPanes.length === 1 ? 290 : 325));
    const svgH = hdrH + priceH + lowerPanes.length * (lpH + gapH) + xH;

    if (!c || !c.bars || c.bars.length < 2) {{
      return '<div class="he-panel he-empty" style="width:' + pw + 'px;height:' + svgH + 'px;">' +
        '<div><div style="font-weight:800;margin-bottom:4px;color:' + txtMain + ';">' + esc(label) + '</div>' +
        'No candle data loaded for ' + esc(HC.scanTf) + 'm</div></div>';
    }}

    const bars = c.bars;
    const n = bars.length;
    const leftPad = 3;
    const plotW = pw - axW - leftPad - 2;
    const step = plotW / n;
    const cw = Math.max(1.8, Math.min(7, Math.floor(step * 0.65)));
    const cx = function(i) {{ return leftPad + (i + 0.5) * step; }};

    let pMin = Infinity, pMax = -Infinity;
    for (let i = 0; i < n; i++) {{
      const b = bars[i];
      if (b[3] > pMax) pMax = b[3];
      if (b[4] < pMin) pMin = b[4];
      if (b[6] !== null && isFinite(b[6])) {{ if (b[6] > pMax) pMax = b[6]; if (b[6] < pMin) pMin = b[6]; }}
      if (b[8] !== null && isFinite(b[8])) {{ if (b[8] > pMax) pMax = b[8]; if (b[8] < pMin) pMin = b[8]; }}
    }}
    if (!isFinite(pMin) || !isFinite(pMax) || pMax <= pMin) {{ pMin = bars[n - 1][5] * 0.99; pMax = bars[n - 1][5] * 1.01 || 1; }}
    const pPad = (pMax - pMin) * 0.06;
    pMin -= pPad; pMax += pPad;
    const pyTop = hdrH + 3, pyBot = hdrH + priceH - 3;
    const yP = function(v) {{ return pyTop + (pMax - v) / (pMax - pMin) * (pyBot - pyTop); }};

    const parts = [];
    parts.push('<svg xmlns="http://www.w3.org/2000/svg" width="' + pw + '" height="' + svgH + '" viewBox="0 0 ' + pw + ' ' + svgH + '" style="display:block;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">');
    parts.push('<rect x="0" y="0" width="' + pw + '" height="' + svgH + '" fill="' + bg + '"/>');
    parts.push('<rect x="0" y="0" width="' + pw + '" height="' + hdrH + '" fill="' + accentBg + '"/>');

    const last = bars[n - 1];
    const pctCol = pctPos ? stUpSolid : stDnSolid;
    const s1Bull = (c.s1 !== null) ? (last[5] > c.s1) : (c.d1 === -1);
    const s3Bull = (c.s3 !== null) ? (last[5] > c.s3) : (c.d3 === -1);
    parts.push('<text x="6" y="14" font-size="10" font-weight="800" fill="' + txtMain + '">' + esc(label) +
      ' <tspan font-size="9" font-weight="600" fill="' + txtMut + '">· ' + esc(c.tf) + '</tspan>' +
      '  <tspan font-size="9.5" font-weight="800" fill="' + pctCol + '">' + esc(pctStr) + '</tspan></text>');
    parts.push('<text x="6" y="28" font-size="8.6" font-weight="600" fill="' + txtMut + '">' +
      'C ' + fmtPx(last[5]) +
      ' · ST(3) <tspan fill="' + (s3Bull ? stUpSolid : stDnSolid) + '" font-weight="700">' + (c.s3 !== null ? fmtPx(c.s3) : "—") + '</tspan>' +
      ' · ST(1) <tspan fill="' + (s1Bull ? stUpSolid : stDnSolid) + '" font-weight="700">' + (c.s1 !== null ? fmtPx(c.s1) : "—") + '</tspan></text>');
    parts.push('<line x1="0" y1="' + hdrH + '" x2="' + pw + '" y2="' + hdrH + '" stroke="' + divCol + '" stroke-width="0.9"/>');

    for (let k = 0; k <= 4; k++) {{
      const v = pMin + (pMax - pMin) * (k / 4);
      const yy = yP(v);
      if (yy < pyTop + 2 || yy > pyBot - 2) continue;
      parts.push('<line x1="' + leftPad + '" y1="' + yy.toFixed(1) + '" x2="' + (leftPad + plotW) + '" y2="' + yy.toFixed(1) + '" stroke="' + grid + '" stroke-width="1"/>');
      parts.push('<text x="' + (leftPad + plotW + 3) + '" y="' + (yy + 3).toFixed(1) + '" font-size="8.2" fill="' + txtMut + '">' + fmtPx(v) + '</text>');
    }}
    parts.push('<line x1="' + (leftPad + plotW) + '" y1="' + hdrH + '" x2="' + (leftPad + plotW) + '" y2="' + (svgH - xH) + '" stroke="' + divCol + '" stroke-width="0.8"/>');

    const xBase = svgH - xH;
    let lastTickX = -999;
    const dayXs = [];
    for (let i = 0; i < n; i++) {{
      const x = cx(i);
      if (bars[i][1]) {{
        dayXs.push(x);
        parts.push('<line x1="' + x.toFixed(1) + '" y1="' + hdrH + '" x2="' + x.toFixed(1) + '" y2="' + xBase + '" stroke="' + dayCol + '" stroke-width="1" stroke-dasharray="1.5 2.5"/>');
        parts.push('<text x="' + x.toFixed(1) + '" y="' + (xBase + 11) + '" font-size="8.2" font-weight="800" text-anchor="middle" fill="' + txtMain + '">' + esc(bars[i][1]) + '</text>');
      }}
    }}
    for (let i = 0; i < n; i++) {{
      if (bars[i][1]) continue;
      const x = cx(i);
      if (x - lastTickX < 52) continue;
      let tooClose = false;
      for (let d = 0; d < dayXs.length; d++) {{ if (Math.abs(x - dayXs[d]) < 24) {{ tooClose = true; break; }} }}
      if (tooClose) continue;
      parts.push('<text x="' + x.toFixed(1) + '" y="' + (xBase + 11) + '" font-size="7.8" text-anchor="middle" fill="' + txtMut + '">' + esc(bars[i][0]) + '</text>');
      lastTickX = x;
    }}

    if (HC.showCloud) {{
      for (let i = 1; i < n; i++) {{
        const a = bars[i - 1], b = bars[i];
        if (a[6] === null || a[8] === null || b[6] === null || b[8] === null) continue;
        let fillC;
        if (b[7] === -1 && b[9] === -1) fillC = D ? "rgba(0,128,0,0.22)" : "rgba(0,128,0,0.15)";
        else if (b[7] === 1 && b[9] === 1) fillC = D ? "rgba(255,0,0,0.20)" : "rgba(255,0,0,0.15)";
        else fillC = D ? "rgba(128,128,128,0.18)" : "rgba(128,128,128,0.15)";
        const x1 = cx(i - 1).toFixed(1), x2 = cx(i).toFixed(1);
        parts.push('<polygon points="' + x1 + ',' + yP(a[6]).toFixed(1) + ' ' + x2 + ',' + yP(b[6]).toFixed(1) + ' ' + x2 + ',' + yP(b[8]).toFixed(1) + ' ' + x1 + ',' + yP(a[8]).toFixed(1) + '" fill="' + fillC + '"/>');
      }}
    }}

    for (let i = 0; i < n; i++) {{
      const b = bars[i], x = cx(i), isBull = b[5] >= b[2];
      const yo = yP(b[2]), yc = yP(b[5]), yh = yP(b[3]), yl = yP(b[4]);
      const bTop = Math.min(yo, yc), bH = Math.max(1.1, Math.abs(yo - yc));
      const wickC = isBull ? bullEdge : bearFill;
      parts.push('<line x1="' + x.toFixed(1) + '" y1="' + yh.toFixed(1) + '" x2="' + x.toFixed(1) + '" y2="' + yl.toFixed(1) + '" stroke="' + wickC + '" stroke-width="0.85"/>');
      if (isBull) parts.push('<rect x="' + (x - cw / 2).toFixed(1) + '" y="' + bTop.toFixed(1) + '" width="' + cw + '" height="' + bH.toFixed(1) + '" fill="' + bullFill + '" stroke="' + bullEdge + '" stroke-width="0.85"/>');
      else parts.push('<rect x="' + (x - cw / 2).toFixed(1) + '" y="' + bTop.toFixed(1) + '" width="' + cw + '" height="' + bH.toFixed(1) + '" fill="' + bearFill + '" stroke="' + bearFill + '" stroke-width="0.4"/>');
    }}

    function drawSt(valIdx) {{
      for (let i = 1; i < n; i++) {{
        const pv = bars[i - 1][valIdx], cv = bars[i][valIdx];
        if (pv === null || cv === null || !isFinite(pv) || !isFinite(cv)) continue;
        parts.push('<line x1="' + cx(i - 1).toFixed(1) + '" y1="' + yP(pv).toFixed(1) + '" x2="' + cx(i).toFixed(1) + '" y2="' + yP(cv).toFixed(1) + '" stroke="' + ((bars[i][5] > cv) ? stUp : stDn) + '" stroke-width="1"/>');
      }}
    }}
    drawSt(8);
    drawSt(6);

    const yLtp = yP(last[5]);
    if (HC.showPriceLine) {{
      parts.push('<line x1="' + leftPad + '" y1="' + yLtp.toFixed(1) + '" x2="' + (leftPad + plotW) + '" y2="' + yLtp.toFixed(1) + '" stroke="' + ltpCol + '" stroke-width="0.85" stroke-dasharray="1.5 2"/>');
    }}
    const pPills = [{{ y: yLtp, bg: ltpCol, fg: ltpFg, txt: fmtPx(last[5]) }}];
    if (c.s1 !== null) pPills.push({{ y: yP(c.s1), bg: s1Bull ? stUpSolid : stDnSolid, fg: "#fff", txt: fmtPx(c.s1) }});
    if (c.s3 !== null) pPills.push({{ y: yP(c.s3), bg: s3Bull ? stUpSolid : stDnSolid, fg: "#fff", txt: fmtPx(c.s3) }});
    const placedP = placePills(pPills, pyTop + 6, pyBot - 6, 12);
    for (let i = 0; i < placedP.length; i++) {{
      const p = placedP[i];
      parts.push('<rect x="' + (leftPad + plotW + 1) + '" y="' + (p.adjY - 6).toFixed(1) + '" width="' + (axW - 2) + '" height="12" rx="2" fill="' + p.bg + '"/>');
      parts.push('<text x="' + (leftPad + plotW + axW / 2) + '" y="' + (p.adjY + 2.8).toFixed(1) + '" font-size="8" font-weight="700" text-anchor="middle" fill="' + p.fg + '">' + esc(p.txt) + '</text>');
    }}

    let curY = hdrH + priceH;
    for (let pi = 0; pi < lowerPanes.length; pi++) {{
      const pType = lowerPanes[pi];
      parts.push('<line x1="0" y1="' + curY + '" x2="' + pw + '" y2="' + curY + '" stroke="' + divCol + '" stroke-width="0.85"/>');
      const pTop = curY + 12, pBot = curY + lpH - 3, pMidY = (pTop + pBot) / 2;
      if (pType === "rsi") {{
        let rMin = 28, rMax = 72;
        for (let i = 0; i < n; i++) {{ const rv = bars[i][10]; if (rv !== null && isFinite(rv)) {{ if (rv < rMin) rMin = rv; if (rv > rMax) rMax = rv; }} }}
        rMin -= 4; rMax += 4;
        const yR = function(v) {{ return pTop + (rMax - v) / (rMax - rMin) * (pBot - pTop); }};
        parts.push('<line x1="' + leftPad + '" y1="' + yR(50).toFixed(1) + '" x2="' + (leftPad + plotW) + '" y2="' + yR(50).toFixed(1) + '" stroke="' + txtMut + '" stroke-width="0.7" stroke-dasharray="3 3" opacity="0.6"/>');
        let dR = "";
        for (let i = 0; i < n; i++) {{ const rv = bars[i][10]; if (rv !== null && isFinite(rv)) dR += (dR ? "L" : "M") + cx(i).toFixed(1) + "," + yR(rv).toFixed(1); }}
        if (dR) parts.push('<path d="' + dR + '" fill="none" stroke="' + rsiCol + '" stroke-width="1.1"/>');
        parts.push('<text x="6" y="' + (curY + 9.5) + '" font-size="8" font-weight="600" fill="' + txtMut + '">RSI (21) <tspan fill="' + rsiCol + '" font-weight="700">' + c.rsi.toFixed(1) + '</tspan></text>');
        const rp = placePills([{{ y: yR(c.rsi), bg: rsiCol, txt: c.rsi.toFixed(1) }}], pTop + 3, pBot - 2, 11);
        if (rp.length) {{
          parts.push('<rect x="' + (leftPad + plotW + 1) + '" y="' + (rp[0].adjY - 5.5).toFixed(1) + '" width="' + (axW - 2) + '" height="11" rx="2" fill="' + rp[0].bg + '"/>');
          parts.push('<text x="' + (leftPad + plotW + axW / 2) + '" y="' + (rp[0].adjY + 2.8).toFixed(1) + '" font-size="7.8" font-weight="700" text-anchor="middle" fill="#fff">' + rp[0].txt + '</text>');
        }}
      }} else if (pType === "obv") {{
        parts.push('<text x="6" y="' + (curY + 9.5) + '" font-size="8" font-weight="600" fill="' + txtMut + '">OBV <tspan fill="' + obvCol + '" font-weight="700">' + esc(c.obv_t) + '</tspan></text>');
        if (!c.hv) {{
          parts.push('<text x="' + (leftPad + plotW / 2) + '" y="' + (pMidY + 3) + '" font-size="8.2" text-anchor="middle" fill="' + txtMut + '">No volume</text>');
        }} else {{
          let oMin = Infinity, oMax = -Infinity;
          for (let i = 0; i < n; i++) {{
            const a = bars[i][11], b = bars[i][12];
            if (a !== null && isFinite(a)) {{ if (a < oMin) oMin = a; if (a > oMax) oMax = a; }}
            if (b !== null && isFinite(b)) {{ if (b < oMin) oMin = b; if (b > oMax) oMax = b; }}
          }}
          if (!isFinite(oMin) || oMax <= oMin) {{ oMin = -1; oMax = 1; }}
          const oPad = (oMax - oMin) * 0.1; oMin -= oPad; oMax += oPad;
          const yO = function(v) {{ return pTop + (oMax - v) / (oMax - oMin) * (pBot - pTop); }};
          let dO = "", dS = "";
          for (let i = 0; i < n; i++) {{
            const a = bars[i][11], b = bars[i][12];
            if (a !== null && isFinite(a)) dO += (dO ? "L" : "M") + cx(i).toFixed(1) + "," + yO(a).toFixed(1);
            if (b !== null && isFinite(b)) dS += (dS ? "L" : "M") + cx(i).toFixed(1) + "," + yO(b).toFixed(1);
          }}
          if (dS) parts.push('<path d="' + dS + '" fill="none" stroke="' + obvSmaCol + '" stroke-width="1.05"/>');
          if (dO) parts.push('<path d="' + dO + '" fill="none" stroke="' + obvCol + '" stroke-width="1"/>');
          const lvO = bars[n - 1][11], lvS = bars[n - 1][12];
          const op = placePills([
            (lvO !== null && isFinite(lvO)) ? {{ y: yO(lvO), bg: obvCol, txt: fmtCompact(lvO) }} : null,
            (lvS !== null && isFinite(lvS)) ? {{ y: yO(lvS), bg: obvSmaCol, txt: fmtCompact(lvS) }} : null,
          ], pTop + 3, pBot - 2, 11);
          for (let k = 0; k < op.length; k++) {{
            parts.push('<rect x="' + (leftPad + plotW + 1) + '" y="' + (op[k].adjY - 5.5).toFixed(1) + '" width="' + (axW - 2) + '" height="11" rx="2" fill="' + op[k].bg + '"/>');
            parts.push('<text x="' + (leftPad + plotW + axW / 2) + '" y="' + (op[k].adjY + 2.8).toFixed(1) + '" font-size="7.3" font-weight="700" text-anchor="middle" fill="#fff">' + esc(op[k].txt) + '</text>');
          }}
        }}
      }} else if (pType === "rs") {{
        let rMin = Infinity, rMax = -Infinity;
        for (let i = 0; i < n; i++) {{
          const a = bars[i][13], b = bars[i][14];
          if (a !== null && isFinite(a)) {{ if (a < rMin) rMin = a; if (a > rMax) rMax = a; }}
          if (b !== null && isFinite(b)) {{ if (b < rMin) rMin = b; if (b > rMax) rMax = b; }}
        }}
        if (!isFinite(rMin) || rMax <= rMin) {{ rMin = 0.99; rMax = 1.01; }}
        const rPad = (rMax - rMin) * 0.1; rMin -= rPad; rMax += rPad;
        const yS = function(v) {{ return pTop + (rMax - v) / (rMax - rMin) * (pBot - pTop); }};
        let d1 = "", d2 = "";
        for (let i = 0; i < n; i++) {{
          const a = bars[i][13], b = bars[i][14];
          if (a !== null && isFinite(a)) d1 += (d1 ? "L" : "M") + cx(i).toFixed(1) + "," + yS(a).toFixed(1);
          if (b !== null && isFinite(b)) d2 += (d2 ? "L" : "M") + cx(i).toFixed(1) + "," + yS(b).toFixed(1);
        }}
        if (d2) parts.push('<path d="' + d2 + '" fill="none" stroke="' + rsSmaCol + '" stroke-width="1.05"/>');
        if (d1) parts.push('<path d="' + d1 + '" fill="none" stroke="' + rsCol + '" stroke-width="1"/>');
        parts.push('<text x="6" y="' + (curY + 9.5) + '" font-size="8" font-weight="600" fill="' + txtMut + '">RS <tspan fill="' + rsCol + '" font-weight="700">' + fmtRs(c.rs) + '</tspan></text>');
        const sp = placePills([
          {{ y: yS(c.rs), bg: rsCol, txt: fmtRs(c.rs) }},
          {{ y: yS(c.rs50), bg: rsSmaCol, txt: fmtRs(c.rs50) }},
        ], pTop + 3, pBot - 2, 11);
        for (let k = 0; k < sp.length; k++) {{
          parts.push('<rect x="' + (leftPad + plotW + 1) + '" y="' + (sp[k].adjY - 5.5).toFixed(1) + '" width="' + (axW - 2) + '" height="11" rx="2" fill="' + sp[k].bg + '"/>');
          parts.push('<text x="' + (leftPad + plotW + axW / 2) + '" y="' + (sp[k].adjY + 2.8).toFixed(1) + '" font-size="7.6" font-weight="700" text-anchor="middle" fill="#fff">' + esc(sp[k].txt) + '</text>');
        }}
      }}
      curY += lpH + gapH;
    }}
    parts.push('<line x1="0" y1="' + xBase + '" x2="' + pw + '" y2="' + xBase + '" stroke="' + divCol + '" stroke-width="0.85"/>');
    parts.push('</svg>');
    const miniHtml = (HC.showMiniTbl && showMini) ? renderHeMini(c, htInfo, hdrH) : "";
    return '<div class="he-panel" style="width:' + pw + 'px;height:' + svgH + 'px;">' + parts.join("") + miniHtml + '</div>';
  }}

  let curPopupMode = "all";
  function showPopup(rid, mode, x, y) {{
    const ch = CHARTS[rid], m = META[rid];
    if (!ch || !m) return;
    curPopupMode = mode || "all";
    const vw = window.innerWidth;
    const ceBg = HC.dark ? "rgba(22,163,74,0.14)" : "rgba(22,163,74,0.08)";
    const spBg = HC.dark ? "rgba(56,189,248,0.14)" : "rgba(37,99,235,0.07)";
    const peBg = HC.dark ? "rgba(220,38,38,0.14)" : "rgba(220,38,38,0.08)";
    if (curPopupMode === "ce") {{
      const pw = Math.max(220, Math.min(HC.chartW, vw - 24));
      popup.innerHTML = '<div class="he-row">' + renderPanel(ch.ce, m.ceLbl, m.cePct, m.cePctPos, ceBg, pw, true, m.ceHtf) + '</div>';
    }} else if (curPopupMode === "pe") {{
      const pw = Math.max(220, Math.min(HC.chartW, vw - 24));
      popup.innerHTML = '<div class="he-row">' + renderPanel(ch.pe, m.peLbl, m.pePct, m.pePctPos, peBg, pw, true, m.peHtf) + '</div>';
    }} else {{
      const pw = Math.max(220, Math.min(HC.chartW, Math.floor((vw - 24) / 3)));
      popup.innerHTML = '<div class="he-row">' +
        renderPanel(ch.ce, m.ceLbl, m.cePct, m.cePctPos, ceBg, pw, false, m.ceHtf) +
        renderPanel(ch.sp, m.spLbl, m.spPct, m.spPctPos, spBg, pw, true, m.spHtf) +
        renderPanel(ch.pe, m.peLbl, m.pePct, m.pePctPos, peBg, pw, false, m.peHtf) +
        '</div>';
    }}
    popup.style.display = "block";
    movePopup(x, y);
  }}
  function movePopup(x, y) {{
    const pw = popup.offsetWidth || 440, ph = popup.offsetHeight || 420;
    const vw = window.innerWidth, vh = window.innerHeight;
    let left, top;
    if (curPopupMode === "ce" || curPopupMode === "pe") {{
      left = x + 18;
      if (left + pw > vw - 8) left = x - pw - 14;
      if (left < 6) left = Math.max(4, Math.min(vw - pw - 4, Math.floor((vw - pw) / 2)));
      top = y - Math.floor(ph * 0.35);
      if (top + ph > vh - 6) top = vh - ph - 6;
      if (top < 6) top = 6;
    }} else {{
      left = Math.max(4, Math.min(vw - pw - 4, Math.floor((vw - pw) / 2)));
      top = y + 20;
      if (top + ph > vh - 6) top = y - ph - 14;
      if (top < 6) top = Math.max(4, Math.floor((vh - ph) / 2));
    }}
    popup.style.left = left + "px";
    popup.style.top = top + "px";
  }}

  tbody.addEventListener("mouseover", function(e) {{
    const td = e.target.closest("td.td-hover");
    if (!td) return;
    showPopup(td.getAttribute("data-rid"), td.getAttribute("data-mode"), e.clientX, e.clientY);
  }});
  tbody.addEventListener("mousemove", function(e) {{
    const td = e.target.closest("td.td-hover");
    if (!td) {{ popup.style.display = "none"; return; }}
    if (popup.style.display === "block") movePopup(e.clientX, e.clientY);
  }});
  tbody.addEventListener("mouseout", function(e) {{
    const td = e.target.closest("td.td-hover");
    if (!td) return;
    if (!td.contains(e.relatedTarget)) popup.style.display = "none";
  }});
  tbody.addEventListener("mouseleave", function() {{ popup.style.display = "none"; }});

  const heCtx = document.getElementById("he-ctx-menu");
  function hideHeCtx() {{ heCtx.style.display = "none"; }}
  tbody.addEventListener("contextmenu", function(e) {{
    const td = e.target.closest("td.td-tv");
    if (!td) return;
    const sym = String(td.getAttribute("data-tv") || td.textContent || "").trim().replace(/,+$/, "").trim();
    if (!sym || sym === "—") return;
    e.preventDefault();
    e.stopPropagation();
    popup.style.display = "none";
    const chartUrl = "https://in.tradingview.com/chart/?symbol=" + encodeURIComponent(sym) + "&interval=" + encodeURIComponent(HC.scanTf);
    heCtx.innerHTML =
      '<div class="ctx-hdr">' + esc(sym) + '</div>' +
      '<a href="' + chartUrl + '" target="_blank" rel="noopener noreferrer" data-ctx-close="1">📈 Open Chart (' + esc(HC.scanTf) + ')</a>' +
      '<button type="button" data-ctx-copy="' + esc(sym) + '">📋 Copy Ticker</button>';
    heCtx.style.display = "block";
    const mw = heCtx.offsetWidth || 205, mh = heCtx.offsetHeight || 95;
    let left = e.clientX + 4, top = e.clientY + 4;
    if (left + mw > window.innerWidth - 6) left = Math.max(6, e.clientX - mw - 4);
    if (top + mh > window.innerHeight - 6) top = Math.max(6, e.clientY - mh - 4);
    heCtx.style.left = left + "px";
    heCtx.style.top = top + "px";
  }});
  heCtx.addEventListener("click", function(e) {{
    const btn = e.target.closest("[data-ctx-copy]");
    if (btn) {{
      const txt = btn.getAttribute("data-ctx-copy") || "";
      const ta = document.createElement("textarea");
      ta.value = txt;
      ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.focus(); ta.select();
      try {{ document.execCommand("copy"); showHeToast("Copied " + txt); }} catch (_) {{}}
      document.body.removeChild(ta);
      hideHeCtx();
      return;
    }}
    if (e.target.closest("[data-ctx-close]")) setTimeout(hideHeCtx, 30);
  }});
  document.addEventListener("mousedown", function(e) {{ if (!heCtx.contains(e.target)) hideHeCtx(); }});
  document.addEventListener("keydown", function(e) {{ if (e.key === "Escape") hideHeCtx(); }});
  document.querySelector(".wrap").addEventListener("scroll", hideHeCtx);

  // Spreadsheet-style Click / Shift+Click / Drag cell & column selection + Ctrl+C copy
  const heToast = document.getElementById("he-copy-toast");
  let anchorPos = null;
  let focusPos = null;
  let isDragging = false;
  let toastTimer = null;

  function showHeToast(msg) {{
    heToast.textContent = msg;
    heToast.style.display = "block";
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function() {{ heToast.style.display = "none"; }}, 1200);
  }}

  function getCellPos(td) {{
    if (!td || !td.parentElement) return null;
    const rows = Array.from(tbody.querySelectorAll("tr"));
    const r = rows.indexOf(td.parentElement);
    const c = td.cellIndex;
    if (r < 0 || c < 0) return null;
    return {{ r: r, c: c }};
  }}

  function clearSelection() {{
    tbody.querySelectorAll("td.cell-sel, td.cell-anchor").forEach(function(el) {{
      el.classList.remove("cell-sel", "cell-anchor");
    }});
    anchorPos = null;
    focusPos = null;
  }}

  function applySelection() {{
    tbody.querySelectorAll("td.cell-sel, td.cell-anchor").forEach(function(el) {{
      el.classList.remove("cell-sel", "cell-anchor");
    }});
    if (!anchorPos || !focusPos) return;
    const r1 = Math.min(anchorPos.r, focusPos.r);
    const r2 = Math.max(anchorPos.r, focusPos.r);
    const c1 = Math.min(anchorPos.c, focusPos.c);
    const c2 = Math.max(anchorPos.c, focusPos.c);
    const rows = tbody.querySelectorAll("tr");
    for (let r = r1; r <= r2; r++) {{
      const tr = rows[r];
      if (!tr) continue;
      for (let c = c1; c <= c2; c++) {{
        const cell = tr.children[c];
        if (!cell) continue;
        cell.classList.add("cell-sel");
        if (r === anchorPos.r && c === anchorPos.c) cell.classList.add("cell-anchor");
      }}
    }}
  }}

  function getSelectedText() {{
    if (!anchorPos || !focusPos) return {{ text: "", count: 0 }};
    const r1 = Math.min(anchorPos.r, focusPos.r);
    const r2 = Math.max(anchorPos.r, focusPos.r);
    const c1 = Math.min(anchorPos.c, focusPos.c);
    const c2 = Math.max(anchorPos.c, focusPos.c);
    const rows = tbody.querySelectorAll("tr");
    const lines = [];
    let count = 0;
    for (let r = r1; r <= r2; r++) {{
      const tr = rows[r];
      if (!tr) continue;
      const vals = [];
      for (let c = c1; c <= c2; c++) {{
        const cell = tr.children[c];
        if (!cell) continue;
        vals.push(cell.textContent.trim());
        count++;
      }}
      lines.push(vals.join("\\t"));
    }}
    return {{ text: lines.join("\\n"), count: count }};
  }}

  function copySelectedToClipboard(ev) {{
    const res = getSelectedText();
    if (!res.count) return;
    if (ev && ev.clipboardData) {{
      ev.preventDefault();
      ev.clipboardData.setData("text/plain", res.text);
      showHeToast("Copied " + res.count + (res.count === 1 ? " cell" : " cells"));
      return;
    }}
    const ta = document.createElement("textarea");
    ta.value = res.text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    ta.style.top = "0";
    ta.style.left = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    let ok = false;
    try {{ ok = document.execCommand("copy"); }} catch (_) {{ ok = false; }}
    document.body.removeChild(ta);
    if (!ok && navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(res.text).then(function() {{
        showHeToast("Copied " + res.count + (res.count === 1 ? " cell" : " cells"));
      }}).catch(function() {{}});
    }} else if (ok) {{
      showHeToast("Copied " + res.count + (res.count === 1 ? " cell" : " cells"));
    }}
  }}

  tbody.addEventListener("mousedown", function(e) {{
    if (e.button !== 0) return;
    const td = e.target.closest("td");
    if (!td) return;
    const pos = getCellPos(td);
    if (!pos) return;
    e.preventDefault();
    window.focus();
    if (e.shiftKey && anchorPos) {{
      focusPos = pos;
    }} else {{
      anchorPos = pos;
      focusPos = pos;
      isDragging = true;
    }}
    applySelection();
  }});

  tbody.addEventListener("mouseenter", function(e) {{
    if (!isDragging || !anchorPos) return;
    const td = e.target.closest("td");
    if (!td) return;
    const pos = getCellPos(td);
    if (!pos) return;
    focusPos = pos;
    applySelection();
  }}, true);

  document.addEventListener("mouseup", function() {{ isDragging = false; }});

  document.addEventListener("keydown", function(e) {{
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "c") {{
      if (anchorPos && focusPos) {{
        e.preventDefault();
        copySelectedToClipboard(null);
      }}
    }} else if (e.key === "Escape") {{
      clearSelection();
    }}
  }});

  document.addEventListener("copy", function(e) {{
    if (anchorPos && focusPos) copySelectedToClipboard(e);
  }});

  let sortCol = -1, sortAsc = false;
  tbl.querySelectorAll("thead th[data-col]").forEach(function(th) {{
    th.addEventListener("click", function() {{
      clearSelection();
      const col = parseInt(th.getAttribute("data-col"), 10);
      const isNum = th.getAttribute("data-type") === "num";
      if (sortCol === col) sortAsc = !sortAsc;
      else {{ sortCol = col; sortAsc = !isNum; }}
      tbl.querySelectorAll("thead th").forEach(function(h) {{ h.classList.remove("sort-asc", "sort-desc"); }});
      th.classList.add(sortAsc ? "sort-asc" : "sort-desc");
      const rows = Array.from(tbody.querySelectorAll("tr"));
      rows.sort(function(a, b) {{
        const av = a.children[col].getAttribute("data-val") || "";
        const bv = b.children[col].getAttribute("data-val") || "";
        if (isNum) {{
          const an = av === "" ? -Infinity : parseFloat(av);
          const bn = bv === "" ? -Infinity : parseFloat(bv);
          return sortAsc ? (an - bn) : (bn - an);
        }}
        return sortAsc ? av.localeCompare(bv) : bv.localeCompare(av);
      }});
      rows.forEach(function(r, idx) {{
        r.children[0].textContent = String(idx + 1);
        r.children[0].setAttribute("data-val", String(idx + 1));
        tbody.appendChild(r);
      }});
    }});
  }});
}})();
</script>
</body>
</html>"""

    st.iframe(html_doc, width="stretch", height=iframe_h)


# =====================================================================
# INTERACTIVE 4-PANE TRADINGVIEW LIGHTWEIGHT CHARTS (MomentumDesk Engine)
# =====================================================================
@st.cache_data(show_spinner=False)
def _load_lwc_js() -> str:
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "lightweight-charts.standalone.production.js")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return f.read()
    return ""


def _build_qt_lwc_html(
    sym_label: str,
    payload: Optional[Dict[str, Any]],
    tv_url: str,
    show_cloud: bool = False,
    show_rsi: bool = True,
    show_obv: bool = True,
    show_rs: bool = True,
    show_price_line: bool = True,
    dark: bool = False,
) -> Tuple[str, int]:
    """Interactive Q-Trend Lightweight Charts workbench (pan, zoom, price-scale wheel, synced crosshair, Fit)."""
    lwc_js = _load_lwc_js()
    if not lwc_js or not payload or not payload.get("bars"):
        return (
            '<div style="height:360px;display:flex;align-items:center;justify-content:center;'
            'border:1px solid #cbd5e1;border-radius:10px;font-weight:600;color:#64748b;">'
            'No candle data available for this instrument / timeframe.</div>',
            370,
        )

    panes_meta: List[Tuple[str, int]] = [("price", 320)]
    if show_rsi:
        panes_meta.append(("rsi", 96))
    if show_obv:
        panes_meta.append(("obv", 96))
    if show_rs:
        panes_meta.append(("rs", 110))
    total_chart_h = sum(h for _, h in panes_meta)
    iframe_h = total_chart_h + 52

    pane_divs = []
    for idx_p, (pk, ph) in enumerate(panes_meta):
        last_cls = " last" if idx_p == len(panes_meta) - 1 else ""
        extra = ""
        if pk == "price":
            extra = (
                '<canvas id="st-cloud-cv"></canvas>'
                '<div class="mom-chip"><span class="mom-b" id="st-chip"></span>'
                '<button type="button" class="fit-btn" id="fit-btn" title="Reset price &amp; time scales">↺ Fit</button></div>'
            )
        elif pk == "obv":
            extra = '<div id="no-vol-msg" style="display:none;position:absolute;left:50%;top:55%;transform:translate(-50%,-50%);z-index:8;font-size:11px;font-weight:700;color:#94a3b8;pointer-events:none;">No volume data</div>'
        pane_divs.append(f'<div class="pane{last_cls}" id="pane-{pk}" style="height:{ph}px;"><div class="leg" id="leg-{pk}"></div>{extra}</div>')

    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    pane_keys_json = json.dumps([pk for pk, _ in panes_meta])
    bg = "#0f172a" if dark else "#ffffff"
    txt_main = "#e2e8f0" if dark else "#0f172a"
    txt_mut = "#94a3b8" if dark else "#475569"
    grid_col = "rgba(148,163,184,0.12)" if dark else "#f1f5f9"
    border_col = "#334155" if dark else "#d5dce6"
    pane_div_col = "#1e293b" if dark else "#e2e8f0"
    leg_bg = "rgba(15,23,42,0.86)" if dark else "rgba(255,255,255,0.88)"
    chip_bg = "#1e293b" if dark else "#f1f5f9"
    bull_fill = "#0f172a" if dark else "#ffffff"
    bull_edge = "#cbd5e1" if dark else "#1e293b"
    bear_fill = "#94a3b8" if dark else "#334155"
    ltp_col = "#e2e8f0" if dark else "#0f172a"
    st_up = "rgba(34,197,94,0.82)" if dark else "rgba(0,128,0,0.75)"
    st_dn = "rgba(220,38,38,0.85)" if dark else "rgba(128,0,0,0.75)"
    st_up_solid = "#22c55e" if dark else "#008000"
    st_dn_solid = "#dc2626" if dark else "#800000"
    rsi_col = "#a78bfa" if dark else "#7c3aed"
    obv_col = "#f87171" if dark else "#ef4444"
    obv_sma_col = "#38bdf8" if dark else "#0ea5e9"
    rs_col = "#94a3b8" if dark else "#64748b"
    rs_sma_col = "#60a5fa" if dark else "#2563eb"

    html_doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box;font-family:ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif;}}
body{{margin:0;padding:0 0 4px;background:transparent;color:{txt_main};}}
.tv-shell{{position:relative;background:{bg};border:1px solid {border_col};border-radius:10px;overflow:hidden;box-shadow:0 3px 12px rgba(15,23,42,0.06);}}
#tv-vxhair{{position:absolute;top:0;bottom:24px;width:0;border-left:1px dashed #64748b;z-index:12;pointer-events:none;display:none;}}
#tv-time-pill{{position:absolute;bottom:2px;transform:translateX(-50%);background:{txt_main};color:{bg};font-size:10px;font-weight:700;padding:2px 8px;border-radius:3px;white-space:nowrap;z-index:14;pointer-events:none;display:none;font-variant-numeric:tabular-nums;}}
.pane{{position:relative;width:100%;border-bottom:1px solid {pane_div_col};}}
.pane.last{{border-bottom:none;}}
.pane .tv-lightweight-charts table td:last-child,
.pane .tv-lightweight-charts table td:last-child canvas,
.pane.last .tv-lightweight-charts table tr:last-child td,
.pane.last .tv-lightweight-charts table tr:last-child canvas{{touch-action:none !important;}}
.leg{{position:absolute;top:5px;left:8px;z-index:10;pointer-events:none;background:{leg_bg};backdrop-filter:blur(2px);padding:2px 6px;border-radius:4px;font-size:10.5px;font-weight:700;color:{txt_mut};display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-variant-numeric:tabular-nums;}}
.tf-chip{{background:{chip_bg};border:1px solid {border_col};color:{txt_main};padding:1px 6px;border-radius:4px;font-size:10px;font-weight:800;}}
.mom-chip{{position:absolute;top:5px;right:78px;z-index:10;display:flex;align-items:center;gap:5px;}}
.mom-b{{padding:2px 8px;border-radius:5px;font-size:10px;font-weight:800;border:1px solid transparent;pointer-events:none;}}
.fit-btn{{border:1px solid {border_col};background:{bg};color:{txt_main};border-radius:5px;padding:2px 8px;font-size:10px;font-weight:800;cursor:pointer;line-height:1.3;}}
.fit-btn:hover{{border-color:#2563eb;color:#2563eb;}}
#st-cloud-cv{{position:absolute;inset:0;z-index:6;pointer-events:none;}}
.tv-tip{{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-top:6px;padding:0 3px;font-size:11.3px;color:{txt_mut};user-select:none;}}
.tv-tip b{{color:#2563eb;}}
.tv-tip .lnk{{cursor:pointer;font-weight:600;}}
@media (max-width:600px){{
  .leg{{font-size:9px;gap:4px;max-width:calc(100% - 125px);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex-wrap:nowrap;}}
  .mom-chip{{right:58px;gap:3px;}}
}}
</style></head><body>
<div class="tv-shell" id="tv-shell">
  {"".join(pane_divs)}
  <div id="tv-vxhair"></div>
  <div id="tv-time-pill"></div>
</div>
<div class="tv-tip">
  <span>Drag chart to pan · Drag price/time scale to stretch &amp; zoom · Wheel to zoom · Double-click axis to auto-fit</span>
  <span class="lnk" id="wb-note">Double-click chart to open <b>{html_lib.escape(sym_label)}</b> in TradingView ↗</span>
</div>
<script>{lwc_js}</script>
<script>
const P = {data_json};
const PANE_KEYS = {pane_keys_json};
const URL_TV = {json.dumps(tv_url)};
const SYM_LBL = {json.dumps(sym_label)};
const SHOW_CLOUD = {json.dumps(bool(show_cloud))};
const SHOW_PLINE = {json.dumps(bool(show_price_line))};
const DARK = {json.dumps(bool(dark))};
const bars = P.bars || [];
const rawTimes = P.times || [];
const isDaily = String(P.tf || "").toUpperCase() === "D";
const tfLbl = isDaily ? "1D" : (/^\\d+$/.test(String(P.tf || "")) ? P.tf + "m" : String(P.tf || ""));

const times = [];
let prevT = 0;
for (let i = 0; i < bars.length; i++) {{
  let t = (rawTimes[i] !== undefined && rawTimes[i] !== null) ? Number(rawTimes[i]) : (1735600000 + i * 900);
  if (i > 0 && t <= prevT) t = prevT + 1;
  prevT = t;
  times.push(t);
}}
const tIdx = new Map();
times.forEach((t, i) => tIdx.set(t, i));

const fp = (v, d = 2) => (v === null || v === undefined || !isFinite(v)) ? "—" : Number(v).toFixed(d);
const fk = (v) => {{
  if (v === null || v === undefined || !isFinite(v)) return "—";
  const av = Math.abs(v), pf = v < 0 ? "-" : "";
  if (av >= 1e9) return pf + (av / 1e9).toFixed(2) + "B";
  if (av >= 1e6) return pf + (av / 1e6).toFixed(2) + "M";
  if (av >= 1e3) return pf + (av / 1e3).toFixed(2) + "K";
  return pf + av.toFixed(0);
}};

const baseOpts = (el, showTime) => ({{
  width: el.clientWidth || 860,
  height: el.clientHeight || 100,
  layout: {{ background: {{ type: "solid", color: "{bg}" }}, textColor: "{txt_mut}", fontSize: 10.5, attributionLogo: showTime }},
  grid: {{ vertLines: {{ color: "{grid_col}", style: 2 }}, horzLines: {{ color: "{grid_col}" }} }},
  crosshair: {{
    mode: LightweightCharts.CrosshairMode.Normal,
    vertLine: {{ visible: false, labelVisible: false }},
    horzLine: {{ color: "#64748b", width: 1, style: 2, labelBackgroundColor: "{txt_main}" }},
  }},
  rightPriceScale: {{
    borderColor: "{border_col}",
    minimumWidth: (el.clientWidth || window.innerWidth) <= 560 ? 54 : 70,
    scaleMargins: {{ top: 0.14, bottom: 0.08 }},
  }},
  timeScale: {{
    borderColor: "{border_col}",
    visible: showTime,
    timeVisible: !isDaily,
    secondsVisible: false,
    rightOffset: 3,
    barSpacing: 7.5,
    minBarSpacing: 0.5,
    tickMarkFormatter: (time, tickMarkType) => {{
      const d = new Date(time * 1000);
      if (tickMarkType === 2) return String(d.getUTCDate());
      if (tickMarkType === 1) return ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][d.getUTCMonth()];
      if (tickMarkType === 0) return String(d.getUTCFullYear());
      try {{
        const lastCh = allCharts[allCharts.length - 1];
        const rng = lastCh ? lastCh.timeScale().getVisibleLogicalRange() : null;
        if (!isDaily && rng && (rng.to - rng.from) <= 55) {{
          return String(d.getUTCHours()).padStart(2, "0") + ":" + String(d.getUTCMinutes()).padStart(2, "0");
        }}
      }} catch (e) {{}}
      return "";
    }},
  }},
  handleScroll: {{ mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: true }},
  handleScale: {{ axisPressedMouseMove: {{ time: true, price: true }}, mouseWheel: true, pinch: true }},
}});

const chartsByKey = {{}};
const elsByKey = {{}};
const allCharts = [];
const allEls = [];
const seriesByKey = {{}};
const marginsByKey = {{}};

PANE_KEYS.forEach((pk, pi) => {{
  const el = document.getElementById("pane-" + pk);
  const ch = LightweightCharts.createChart(el, baseOpts(el, pi === PANE_KEYS.length - 1));
  chartsByKey[pk] = ch;
  elsByKey[pk] = el;
  allCharts.push(ch);
  allEls.push(el);
  seriesByKey[pk] = [];
}});

// ---- PANE 1: Candles + Dual Supertrend (close > ST colors matching chart look.txt) ----
const p1 = elsByKey["price"], c1 = chartsByKey["price"];
const cloudCv = document.getElementById("st-cloud-cv");
const candleS = c1.addCandlestickSeries({{
  upColor: "{bull_fill}", downColor: "{bear_fill}",
  borderUpColor: "{bull_edge}", borderDownColor: "{bear_fill}",
  wickUpColor: "{bull_edge}", wickDownColor: "{bear_fill}",
  priceLineVisible: SHOW_PLINE, lastValueVisible: true,
  priceLineColor: "{ltp_col}", priceLineWidth: 1, priceLineStyle: 2,
}});
// Build continuous per-bar colored ST lines via LineSeries with per-point color
const st1S = c1.addLineSeries({{ lineWidth: 1, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false, title: "ST1" }});
const st3S = c1.addLineSeries({{ lineWidth: 1, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false, title: "ST3" }});
const cData = [], st1D = [], st3D = [];
const rsiD = [], obvD = [], obvSD = [], rsD = [], rsSD = [];
for (let i = 0; i < bars.length; i++) {{
  const r = bars[i], t = times[i];
  // [0:t_lbl, 1:o, 2:h, 3:l, 4:c, 5:s1, 6:d1, 7:s3, 8:d3, 9:rsi, 10:obv, 11:obv50, 12:rs, 13:rs50]
  cData.push({{ time: t, open: r[1], high: r[2], low: r[3], close: r[4] }});
  if (r[5] !== null) st1D.push({{ time: t, value: r[5], color: r[4] > r[5] ? "{st_up}" : "{st_dn}" }});
  if (r[7] !== null) st3D.push({{ time: t, value: r[7], color: r[4] > r[7] ? "{st_up}" : "{st_dn}" }});
  if (r[9] !== null) rsiD.push({{ time: t, value: r[9] }});
  if (r[10] !== null) obvD.push({{ time: t, value: r[10] }});
  if (r[11] !== null) obvSD.push({{ time: t, value: r[11] }});
  if (r[12] !== null) rsD.push({{ time: t, value: r[12] }});
  if (r[13] !== null) rsSD.push({{ time: t, value: r[13] }});
}}
candleS.setData(cData);
st1S.setData(st1D);
st3S.setData(st3D);
seriesByKey["price"] = [candleS, st1S, st3S];
marginsByKey["price"] = {{ top: 0.14, bottom: 0.08 }};

// ---- Synced ST Fill Cloud on Canvas (matches chart look.txt CS1/CS2/CS3 at 85% transparency) ----
const drawCloud = () => {{
  if (!cloudCv) return;
  const dpr = window.devicePixelRatio || 1;
  const w = p1.clientWidth || 1, h = p1.clientHeight || 1;
  if (cloudCv.width !== Math.round(w * dpr) || cloudCv.height !== Math.round(h * dpr)) {{
    cloudCv.width = Math.round(w * dpr);
    cloudCv.height = Math.round(h * dpr);
    cloudCv.style.width = w + "px";
    cloudCv.style.height = h + "px";
  }}
  const ctx = cloudCv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!SHOW_CLOUD) return;
  const axisW = c1.priceScale("right").width() || 70;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, Math.max(0, w - axisW), h);
  ctx.clip();
  const ts = c1.timeScale();
  for (let i = 1; i < bars.length; i++) {{
    const a = bars[i - 1], b = bars[i];
    if (a[5] === null || a[7] === null || b[5] === null || b[7] === null) continue;
    const x1 = ts.logicalToCoordinate(i - 1), x2 = ts.logicalToCoordinate(i);
    const ya1 = candleS.priceToCoordinate(a[5]), yb1 = candleS.priceToCoordinate(b[5]);
    const ya3 = candleS.priceToCoordinate(a[7]), yb3 = candleS.priceToCoordinate(b[7]);
    if ([x1, x2, ya1, yb1, ya3, yb3].some(v => v === null || !isFinite(v))) continue;
    if (b[6] === -1 && b[8] === -1) ctx.fillStyle = DARK ? "rgba(0,128,0,0.22)" : "rgba(0,128,0,0.15)";
    else if (b[6] === 1 && b[8] === 1) ctx.fillStyle = DARK ? "rgba(255,0,0,0.20)" : "rgba(255,0,0,0.15)";
    else ctx.fillStyle = DARK ? "rgba(128,128,128,0.18)" : "rgba(128,128,128,0.15)";
    ctx.beginPath();
    ctx.moveTo(x1, ya1);
    ctx.lineTo(x2, yb1);
    ctx.lineTo(x2, yb3);
    ctx.lineTo(x1, ya3);
    ctx.closePath();
    ctx.fill();
  }}
  ctx.restore();
}};

// ---- Lower Panes ----
if (chartsByKey["rsi"]) {{
  const cR = chartsByKey["rsi"];
  cR.priceScale("right").applyOptions({{ scaleMargins: {{ top: 0.14, bottom: 0.12 }} }});
  const sR = cR.addLineSeries({{ color: "{rsi_col}", lineWidth: 1.5, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false }});
  sR.setData(rsiD);
  sR.createPriceLine({{ price: 50, color: "#64748b", lineWidth: 1, lineStyle: 2, axisLabelVisible: false }});
  seriesByKey["rsi"] = [sR];
  marginsByKey["rsi"] = {{ top: 0.14, bottom: 0.12 }};
}}
if (chartsByKey["obv"]) {{
  const cO = chartsByKey["obv"];
  cO.priceScale("right").applyOptions({{ scaleMargins: {{ top: 0.16, bottom: 0.14 }} }});
  if (!P.hv) {{
    document.getElementById("no-vol-msg").style.display = "block";
    seriesByKey["obv"] = [];
  }} else {{
    const sOs = cO.addLineSeries({{ color: "{obv_sma_col}", lineWidth: 1.4, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false, priceFormat: {{ type: "volume" }} }});
    const sO = cO.addLineSeries({{ color: "{obv_col}", lineWidth: 1.4, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false, priceFormat: {{ type: "volume" }} }});
    sOs.setData(obvSD);
    sO.setData(obvD);
    seriesByKey["obv"] = [sO, sOs];
  }}
  marginsByKey["obv"] = {{ top: 0.16, bottom: 0.14 }};
}}
if (chartsByKey["rs"]) {{
  const cS = chartsByKey["rs"];
  cS.priceScale("right").applyOptions({{ scaleMargins: {{ top: 0.16, bottom: 0.16 }} }});
  const sRsM = cS.addLineSeries({{ color: "{rs_sma_col}", lineWidth: 1.4, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false, priceFormat: {{ type: "price", precision: 4, minMove: 0.0001 }} }});
  const sRs = cS.addLineSeries({{ color: "{rs_col}", lineWidth: 1.3, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false, priceFormat: {{ type: "price", precision: 4, minMove: 0.0001 }} }});
  sRsM.setData(rsSD);
  sRs.setData(rsD);
  seriesByKey["rs"] = [sRs, sRsM];
  marginsByKey["rs"] = {{ top: 0.16, bottom: 0.16 }};
}}

// ---- Live Legends ----
const stChip = document.getElementById("st-chip");
const renderLegends = (i) => {{
  const r = bars[i] || bars[bars.length - 1];
  if (!r) return;
  const s1c = r[5] !== null && r[4] > r[5] ? "{st_up_solid}" : "{st_dn_solid}";
  const s3c = r[7] !== null && r[4] > r[7] ? "{st_up_solid}" : "{st_dn_solid}";
  document.getElementById("leg-price").innerHTML =
    '<span class="tf-chip">' + tfLbl + '</span>' +
    '<span style="color:{txt_main};font-weight:800;">' + SYM_LBL + '</span>' +
    '<span>O <b style="color:{txt_main}">' + fp(r[1]) + '</b> H <b style="color:{txt_main}">' + fp(r[2]) + '</b> L <b style="color:{txt_main}">' + fp(r[3]) + '</b> C <b style="color:{txt_main}">' + fp(r[4]) + '</b></span>' +
    '<span>ST(3) <b style="color:' + s3c + '">' + fp(r[7]) + '</b> ST(1) <b style="color:' + s1c + '">' + fp(r[5]) + '</b></span>';
  if (r[6] === -1 && r[8] === -1) {{
    stChip.textContent = "BOTH ST BULL";
    stChip.style.cssText = "background:rgba(22,163,74,0.14);color:{st_up_solid};border-color:rgba(22,163,74,0.4);";
  }} else if (r[6] === 1 && r[8] === 1) {{
    stChip.textContent = "BOTH ST BEAR";
    stChip.style.cssText = "background:rgba(220,38,38,0.14);color:{st_dn_solid};border-color:rgba(220,38,38,0.4);";
  }} else {{
    stChip.textContent = "ST MIXED";
    stChip.style.cssText = "background:rgba(100,116,139,0.15);color:{txt_mut};border-color:rgba(100,116,139,0.35);";
  }}
  if (document.getElementById("leg-rsi")) {{
    document.getElementById("leg-rsi").innerHTML = '<span>RSI (21)</span><b style="color:{rsi_col}">' + fp(r[9]) + '</b>';
  }}
  if (document.getElementById("leg-obv")) {{
    document.getElementById("leg-obv").innerHTML = '<span>OBV (SMA 50)</span>' +
      (P.hv ? '<b style="color:{obv_col}">' + fk(r[10]) + '</b><b style="color:{obv_sma_col}">' + fk(r[11]) + '</b>' : '<span>N/A</span>');
  }}
  if (document.getElementById("leg-rs")) {{
    document.getElementById("leg-rs").innerHTML = '<span>RS / NIFTY (50)</span><b style="color:{rs_col}">' + fp(r[12], 4) + '</b><b style="color:{rs_sma_col}">' + fp(r[13], 4) + '</b>';
  }}
}};
renderLegends(bars.length - 1);

// ---- Sync Time Scales & Vertical Crosshair Across ALL Panes ----
let syncingRange = false, syncingXh = false, activePaneIdx = -1;
const vxh = document.getElementById("tv-vxhair"), tPill = document.getElementById("tv-time-pill");
allCharts.forEach((ch, ci) => {{
  ch.timeScale().subscribeVisibleLogicalRangeChange(range => {{
    if (syncingRange || !range) return;
    syncingRange = true;
    allCharts.forEach((other, oi) => {{ if (oi !== ci) other.timeScale().setVisibleLogicalRange(range); }});
    syncingRange = false;
    requestAnimationFrame(drawCloud);
  }});
}});
["pointermove", "pointerup", "wheel"].forEach(ev => p1.addEventListener(ev, () => requestAnimationFrame(drawCloud), {{ passive: true }}));
allEls.forEach((el, idx) => {{
  el.addEventListener("pointerenter", () => {{ activePaneIdx = idx; }});
  el.addEventListener("pointermove", () => {{ activePaneIdx = idx; }});
}});
document.getElementById("tv-shell").addEventListener("pointerleave", () => {{
  activePaneIdx = -1;
  vxh.style.display = "none";
  tPill.style.display = "none";
  allCharts.forEach(o => o.clearCrosshairPosition());
  renderLegends(bars.length - 1);
}});
allCharts.forEach((ch, ci) => {{
  ch.subscribeCrosshairMove(param => {{
    if (syncingXh) return;
    if (activePaneIdx !== -1 && activePaneIdx !== ci) return;
    syncingXh = true;
    allCharts.forEach((o, oi) => {{ if (oi !== ci) o.clearCrosshairPosition(); }});
    if (!param || !param.time || !param.point) {{
      vxh.style.display = "none";
      tPill.style.display = "none";
      renderLegends(bars.length - 1);
    }} else {{
      const i = tIdx.get(Number(param.time));
      if (i !== undefined) renderLegends(i);
      const axisW = c1.priceScale("right").width() || 70;
      const plotW = Math.max(0, (p1.clientWidth || 860) - axisW);
      if (param.point.x >= 0 && param.point.x <= plotW) {{
        vxh.style.left = Math.round(param.point.x) + "px";
        vxh.style.display = "block";
        tPill.textContent = (i !== undefined && bars[i]) ? bars[i][0] : "";
        tPill.style.left = Math.max(38, Math.min(plotW - 38, Math.round(param.point.x))) + "px";
        tPill.style.display = tPill.textContent ? "block" : "none";
      }} else {{
        vxh.style.display = "none";
        tPill.style.display = "none";
      }}
    }}
    syncingXh = false;
  }});
}});

// ---- Mouse-wheel zoom & drag on Right Price Scale (all panes!) ----
const bindPriceScaleWheel = (chart, el, seriesList, defaultMargins, onRedraw) => {{
  let pr = null;
  const applyPr = (next) => {{
    pr = next;
    const fn = pr ? (() => ({{ priceRange: pr }})) : ((base) => base());
    seriesList.forEach(s => {{ if (s) s.applyOptions({{ autoscaleInfoProvider: fn }}); }});
    chart.priceScale("right").applyOptions({{
      autoScale: true,
      scaleMargins: pr ? {{ top: 0, bottom: 0 }} : defaultMargins,
    }});
    if (onRedraw) requestAnimationFrame(onRedraw);
  }};
  el.addEventListener("wheel", (e) => {{
    const r = el.getBoundingClientRect();
    const axisW = chart.priceScale("right").width() || 70;
    if ((e.clientX - r.left) < (r.width - axisW)) return;
    e.preventDefault();
    e.stopPropagation();
    const refS = seriesList.find(Boolean);
    if (!refS) return;
    const h = el.clientHeight || 100;
    const pTop = refS.coordinateToPrice(0), pBot = refS.coordinateToPrice(h);
    if (pTop === null || pBot === null || !isFinite(pTop) || !isFinite(pBot)) return;
    const curMin = Math.min(pTop, pBot), curMax = Math.max(pTop, pBot), span = curMax - curMin;
    if (!(span > 0)) return;
    const yRel = Math.max(0, Math.min(1, (e.clientY - r.top) / h));
    const anchor = curMax - yRel * span;
    const factor = e.deltaY > 0 ? 1.14 : 0.87;
    const newMin = anchor - (anchor - curMin) * factor;
    const newMax = anchor + (curMax - anchor) * factor;
    if (isFinite(newMin) && isFinite(newMax) && (newMax - newMin) > 1e-6) applyPr({{ minValue: newMin, maxValue: newMax }});
  }}, {{ capture: true, passive: false }});
  el.addEventListener("pointerdown", (e) => {{
    const r = el.getBoundingClientRect();
    const axisW = chart.priceScale("right").width() || 70;
    if ((e.clientX - r.left) >= (r.width - axisW) && pr) {{
      chart.priceScale("right").applyOptions({{ autoScale: false }});
      seriesList.forEach(s => {{ if (s) s.applyOptions({{ autoscaleInfoProvider: (base) => base() }}); }});
      pr = null;
    }}
  }}, {{ capture: true }});
  el.addEventListener("dblclick", (e) => {{
    const r = el.getBoundingClientRect();
    const axisW = chart.priceScale("right").width() || 70;
    if ((e.clientX - r.left) >= (r.width - axisW)) applyPr(null);
  }}, {{ capture: true }});
  return () => {{ if (pr !== null) applyPr(null); else chart.priceScale("right").applyOptions({{ autoScale: true, scaleMargins: defaultMargins }}); }};
}};
const resetPriceScales = PANE_KEYS.map(pk => bindPriceScaleWheel(chartsByKey[pk], elsByKey[pk], seriesByKey[pk], marginsByKey[pk], pk === "price" ? drawCloud : null));

// Auto-fit latest 6 trading dates edge-to-edge on load & Fit button
const getLast6DaysStart = () => {{
  if (isDaily || !times.length) return 0;
  const seen = new Set();
  for (let i = times.length - 1; i >= 0; i--) {{
    const d = new Date(times[i] * 1000);
    const dk = d.getUTCFullYear() + "-" + d.getUTCMonth() + "-" + d.getUTCDate();
    if (!seen.has(dk)) {{
      if (seen.size === 6) return i + 1;
      seen.add(dk);
    }}
  }}
  return 0;
}};
const fitDefault = () => {{
  syncingRange = true;
  const rng = {{ from: getLast6DaysStart() - 0.5, to: bars.length + 2.0 }};
  resetPriceScales.forEach(fn => fn());
  allCharts.forEach(ch => ch.timeScale().setVisibleLogicalRange(rng));
  syncingRange = false;
  requestAnimationFrame(drawCloud);
}};
fitDefault();
document.getElementById("fit-btn").onclick = (e) => {{ e.stopPropagation(); fitDefault(); }};

// Double-click plot area opens TradingView (in.tradingview.com)
const openTV = () => {{ const w = (() => {{ try {{ return window.parent || window; }} catch (e) {{ return window; }} }})(); w.open(URL_TV, "_blank", "noopener"); }};
document.getElementById("wb-note").addEventListener("dblclick", e => {{ e.preventDefault(); openTV(); }});
allEls.forEach((el, idx) => {{
  const inAxis = (cx, cy) => {{
    const r = el.getBoundingClientRect();
    const axisW = c1.priceScale("right").width() || 60;
    return ((cx - r.left) > (r.width - axisW)) || ((idx === allEls.length - 1) && ((cy - r.top) > (r.height - 26)));
  }};
  el.addEventListener("dblclick", e => {{
    if (e.target && e.target.closest && e.target.closest("button")) return;
    if (inAxis(e.clientX, e.clientY)) return;
    openTV();
  }});
}});

const resizeAll = () => {{
  allCharts.forEach((ch, i) => {{
    const el = allEls[i];
    const minW = (el.clientWidth || window.innerWidth) <= 560 ? 54 : 70;
    ch.applyOptions({{ width: Math.max(220, el.clientWidth), height: el.clientHeight, rightPriceScale: {{ minimumWidth: minW }} }});
  }});
  requestAnimationFrame(drawCloud);
}};
const fitFrame = () => {{
  try {{
    const fe = window.frameElement;
    if (!fe) return;
    const h = Math.ceil(document.body.getBoundingClientRect().height) + 6;
    if (h > 200) fe.style.height = h + "px";
  }} catch (e) {{}}
}};
window.addEventListener("resize", () => {{ resizeAll(); fitFrame(); }});
if (typeof ResizeObserver !== "undefined") new ResizeObserver(() => {{ resizeAll(); fitFrame(); }}).observe(document.getElementById("tv-shell"));
setTimeout(() => {{ resizeAll(); fitDefault(); fitFrame(); }}, 90);
setTimeout(() => {{ resizeAll(); fitDefault(); fitFrame(); }}, 320);
</script></body></html>"""
    return html_doc, iframe_h


with st.container(key="qt_tabs_refresh_bar"):
    if st.button(
        "🔄 Refresh",
        key="qt_hover_refresh_btn",
        help="Refresh live LTP, candles & hover charts across Options, Spot, HawkEye, and Chart.",
    ):
        st.session_state.pop("_hc_cache", None)
        st.session_state.pop("_wb_cache", None)
        st.session_state.pop("_vt_htf_metrics_cache", None)
        st.session_state.pop("_vt_htf_cache", None)
        st.session_state["force_refresh_qt"] = True
        st.rerun()

tab_fo, tab_eq, tab_he, tab_ch = st.tabs(
    ["⚡ Options", "📈 Spot", "🦅 HawkEye", "📊 Chart"],
    key="main_section_tabs",
    on_change="rerun",
)
_active_tab = st.session_state.get("main_section_tabs") or "⚡ Options"
is_options_tab = _active_tab == "⚡ Options"
is_eq_tab = _active_tab == "📈 Spot"
is_he_tab = _active_tab == "🦅 HawkEye"
is_ch_tab = _active_tab == "📊 Chart"
_active_seg = "fo" if is_options_tab else ("eq" if is_eq_tab else ("he" if is_he_tab else "ch"))
sf = render_filter_sidebar(show_options_controls=(is_options_tab or is_he_tab), active_segment=_active_seg)

# If user just changed TF / BO period / Back Days in sidebar, refresh benchmark immediately
new_max_bd = max(int(sf["cr_back_days"]), int(sf["st_cr_back_days"]))
if (use_candles and access_token) and (
    sf["scan_tf"] != pre_sf["scan_tf"]
    or sf["bo_period"] != pre_sf["bo_period"]
    or new_max_bd != max_bd
):
    df_bench_scan = _ensure_benchmark_candles(
        bench_inst, api_provider, access_token,
        scan_tf=sf["scan_tf"], bo_period=sf["bo_period"],
        max_back_days=new_max_bd, force_fetch=True,
    )

with tab_eq:
    if not is_eq_tab:
        st.caption("Open the **📈 Spot** tab to load Spot & Indices.")
    else:
        @st.fragment(run_every=run_every)
        def render_eq_tab() -> None:
            outer_ran = st.session_state.pop("_outer_ran_eq", False)
            should_fetch = force_refresh or (not outer_ran) or (not st.session_state.get("_eq_loaded_once", False))
            st.session_state["_eq_loaded_once"] = True

            cur_sf = dict(st.session_state.get("qt_filters", dict(DEFAULT_FILTERS)))
            cur_sf["chk_tv"] = bool(cur_sf.get("eq_chk_tv", False))
            cur_sf["chk_tp"] = bool(cur_sf.get("eq_chk_tp", False))
            cur_sf["chk_broker"] = bool(cur_sf.get("eq_chk_broker", False))
            cur_max_bd = max(int(cur_sf["cr_back_days"]), int(cur_sf["st_cr_back_days"]))
            df_bench_live = (
                _ensure_benchmark_candles(
                    bench_inst, api_provider, access_token,
                    scan_tf=cur_sf["scan_tf"], bo_period=cur_sf["bo_period"],
                    max_back_days=cur_max_bd, force_fetch=should_fetch,
                )
                if (use_candles and access_token)
                else df_bench_scan
            )
            if not access_token:
                st.warning(
                    f"🔐 Not logged in for today ({get_ist_now().strftime('%Y-%m-%d')}) — showing Bhavcopy EOD `LTP` & `% CHG` only. "
                    f"Enter **{api_provider}** credentials in the left sidebar to load live OHLCV candles (`RSI`, `OBV`, `DX-Trend`, `T-Zero`, `BO`)."
                )
            cm_ohlc_map = extract_cm_ohlc_from_bhavcopy(FILES["CM_Bhavcopy"], bo_mode=cur_sf["bo_period"])

            if not access_token and not cm_ohlc_map:
                st.warning(
                    "No live API session and no CM Bhavcopy loaded. Log in via Definedge/Upstox "
                    "OR click Fetch under '1. Equity (CM) Bhavcopy' in the sidebar."
                )
                return

            if cur_sf["show_stock_tb"]:
                if cur_sf.get("use_stock_group", False):
                    _spot_opts = ["All Spot", "Selected Group"]
                    _spot_saved = st.session_state.get("_spot_scope_choice", "Selected Group")
                    spot_scope = st.radio(
                        "Spot Scope",
                        options=_spot_opts,
                        index=_spot_opts.index(_spot_saved) if _spot_saved in _spot_opts else 1,
                        horizontal=True,
                        format_func=lambda x: f"Selected Group ({cur_sf['group_sel']})" if x == "Selected Group" else x,
                        on_change=lambda: st.session_state.__setitem__("_spot_scope_choice", st.session_state.get("spot_scope_radio_grp", "Selected Group")),
                        key="spot_scope_radio_grp",
                        label_visibility="collapsed",
                    )
                else:
                    spot_scope = "All Spot"
                use_spot_group = spot_scope == "Selected Group"
                if use_spot_group:
                    stock_syms = _get_group_symbols(cur_sf["group_sel"])
                    scope_label = cur_sf["group_sel"]
                else:
                    stock_syms = _get_all_fo_stock_symbols(fo_json_df)
                    scope_label = "All Spot"

                stock_insts = resolve_stock_instruments(stock_syms, eq_df, idx_df)
                df_stocks = run_equity_index_scan(
                    stock_insts, cur_sf, api_provider, access_token, ws_creds,
                    use_candles=use_candles, cm_ohlc_map=cm_ohlc_map, df_bench=df_bench_live,
                    fetch_live=should_fetch, cache_label="stocks",
                    auto_fetch_candles=True,
                )

                loaded_spot_c = st.session_state.get("_candles_stocks", {})
                spot_ltp_map = st.session_state.get("_ltp_snap_stocks", {})
                key_field = _key_field(api_provider)
                missing_spot = [i for i in stock_insts if i["symbol"] not in loaded_spot_c]
                if cur_sf.get("use_ltp_flt"):
                    min_l = float(cur_sf.get("ltp_flt_val", 0.0))
                    flt_missing = [i for i in missing_spot if spot_ltp_map.get(i[key_field], 0.0) > min_l]
                    if flt_missing:
                        missing_spot = flt_missing
                loaded_spot_cnt = sum(1 for i in stock_insts if i["symbol"] in loaded_spot_c)

                if not use_spot_group or cur_sf["group_sel"] == "All Groups":
                    sc1, sc2 = st.columns([3.8, 2.2], vertical_alignment="center")
                    sc1.caption(
                        f"Scope: **{scope_label}** ({len(stock_insts)} stocks) · TF: **{cur_sf['scan_tf']}** · "
                        f"Candles loaded: **{loaded_spot_cnt}/{len(stock_insts)}**"
                        + (f" — click button to retry {len(missing_spot)} missing rows" if (access_token and missing_spot) else "")
                    )
                    if access_token and missing_spot and sc2.button(
                        f"⚡ Retry Missing Candles ({len(missing_spot)})",
                        key="spot_scan_candles_btn",
                        use_container_width=True,
                    ):
                        bd_max = max(int(cur_sf["cr_back_days"]), int(cur_sf["st_cr_back_days"]))
                        merged_c = dict(loaded_spot_c)
                        prog = st.progress(0.0, text=f"Loading candles 0/{len(missing_spot)}...")
                        chunk_size = 20
                        for start_i in range(0, len(missing_spot), chunk_size):
                            batch = missing_spot[start_i : start_i + chunk_size]
                            fetched_c = fetch_candles_batch(
                                batch, access_token, provider=api_provider,
                                scan_tf=cur_sf["scan_tf"], bo_mode=cur_sf["bo_period"], max_back_days=bd_max,
                                use_disk_cache=False,
                            )
                            merged_c.update(fetched_c)
                            done = min(start_i + chunk_size, len(missing_spot))
                            prog.progress(done / len(missing_spot), text=f"Loading candles {done}/{len(missing_spot)}...")
                        prog.empty()
                        st.session_state["_candles_stocks"] = merged_c
                        st.rerun()

                _render_kpis(df_stocks, cur_sf, scope_label=scope_label)

            df_idx = pd.DataFrame()
            idx_sf = dict(cur_sf, use_ltp_flt=False)
            if cur_sf["show_idx_tb"]:
                idx_insts = resolve_index_instruments(idx_df)
                df_idx = run_equity_index_scan(
                    idx_insts, idx_sf, api_provider, access_token, ws_creds,
                    use_candles=use_candles, cm_ohlc_map={}, df_bench=df_bench_live,
                    fetch_live=should_fetch, cache_label="indices",
                )
                loaded_idx_c = st.session_state.get("_candles_indices", {})
                missing_idx = [i for i in idx_insts if i["symbol"] not in loaded_idx_c]
                if missing_idx and access_token:
                    ic1, ic2 = st.columns([3.8, 2.2], vertical_alignment="center")
                    ic1.caption(
                        f"Indices loaded: **{len(idx_insts) - len(missing_idx)}/{len(idx_insts)}** · "
                        f"Missing candles: {', '.join(i['symbol'] for i in missing_idx[:6])}"
                        + ("..." if len(missing_idx) > 6 else "")
                    )
                    if ic2.button(
                        f"⚡ Retry Missing Indices ({len(missing_idx)})",
                        key="idx_retry_candles_btn",
                        use_container_width=True,
                    ):
                        bd_max_i = max(int(cur_sf["cr_back_days"]), int(cur_sf["st_cr_back_days"]))
                        merged_ic = dict(loaded_idx_c)
                        fetched_ic = fetch_candles_batch(
                            missing_idx, access_token, provider=api_provider,
                            scan_tf=cur_sf["scan_tf"], bo_mode=cur_sf["bo_period"], max_back_days=bd_max_i,
                            use_disk_cache=False,
                        )
                        merged_ic.update(fetched_ic)
                        st.session_state["_candles_indices"] = merged_ic
                        st.rerun()
                if not cur_sf["show_stock_tb"] and not df_idx.empty:
                    _render_kpis(df_idx, idx_sf, scope_label="Sector Indices")

            popup_ctx_stocks = {
                "api_provider": api_provider,
                "access_token": access_token,
                "bench_inst": bench_inst,
                "df_bench_scan": df_bench_live,
                "candle_map": st.session_state.get("_candles_stocks", {}),
            }
            popup_ctx_idx = {
                "api_provider": api_provider,
                "access_token": access_token,
                "bench_inst": bench_inst,
                "df_bench_scan": df_bench_live,
                "candle_map": st.session_state.get("_candles_indices", {}),
            }

            if cur_sf["show_stock_tb"] and cur_sf["show_idx_tb"]:
                c_stk, c_idx = st.columns(2)
                with c_stk:
                    _render_styled_table(
                        f"STOCKS: {scope_label}  |  TF: {cur_sf['scan_tf']}",
                        df_stocks, cur_sf, key_prefix="qt_stocks", include_fo_cols=False,
                        popup_ctx=popup_ctx_stocks,
                    )
                with c_idx:
                    _render_styled_table(
                        f"INDICES  |  TF: {cur_sf['scan_tf']}",
                        df_idx, idx_sf, key_prefix="qt_indices", include_fo_cols=False,
                        popup_ctx=popup_ctx_idx,
                    )
            elif cur_sf["show_stock_tb"]:
                _render_styled_table(
                    f"STOCKS: {scope_label}  |  TF: {cur_sf['scan_tf']}",
                    df_stocks, cur_sf, key_prefix="qt_stocks", include_fo_cols=False,
                    popup_ctx=popup_ctx_stocks,
                )
            elif cur_sf["show_idx_tb"]:
                _render_styled_table(
                    f"INDICES  |  TF: {cur_sf['scan_tf']}",
                    df_idx, idx_sf, key_prefix="qt_indices", include_fo_cols=False,
                    popup_ctx=popup_ctx_idx,
                )

        render_eq_tab()

with tab_fo:
    if not is_options_tab:
        st.caption("Open the **⚡ Options** tab to load ATM option contracts.")
    elif not os.path.exists(FILES["FO_Bhavcopy"]):
        st.info("Fetch or upload '2. Options Bhavcopy (F&O)' in the sidebar to run Q-Trend scanning on options.")
    else:
        if not access_token:
            st.warning(
                f"🔐 Not logged in for today ({get_ist_now().strftime('%Y-%m-%d')}) — showing F&O Bhavcopy EOD `LTP` & `% CHG` only. "
                f"Log in with **{api_provider}** in the left sidebar to load option OHLCV candles (`RSI`, `OBV`, `DX-Trend`, `T-Zero`, `BO`)."
            )
        strike_file = FILES["Strike_Selection"] if os.path.exists(FILES["Strike_Selection"]) else None
        df_fo, target_exp, _ = process_fo_bhavcopy(
            FILES["FO_Bhavcopy"], fo_json_df,
            target_expiry_index=target_expiry_idx,
            strike_bhav_file=strike_file,
            prev_bhav_file=None,
            bo_mode=sf["bo_period"],
        )
        if df_fo.empty:
            st.warning("No ATM option rows matched between F&O Bhavcopy and NSE.json.")
        else:
            @st.fragment(run_every=run_every)
            def render_fo_tab() -> None:
                outer_ran_fo = st.session_state.pop("_outer_ran_fo", False)
                should_fetch_fo = force_refresh or (not outer_ran_fo) or (not st.session_state.get("_fo_loaded_once", False))
                st.session_state["_fo_loaded_once"] = True

                cur_sf = dict(st.session_state.get("qt_filters", dict(DEFAULT_FILTERS)))
                fo_sf = dict(
                    cur_sf,
                    use_ltp_flt=False,
                    chk_tv=bool(cur_sf.get("fo_chk_tv", False)),
                    chk_tp=bool(cur_sf.get("fo_chk_tp", False)),
                    chk_broker=bool(cur_sf.get("fo_chk_broker", False)),
                )
                cur_max_bd = max(int(fo_sf["cr_back_days"]), int(fo_sf["st_cr_back_days"]))
                df_bench_live = (
                    _ensure_benchmark_candles(
                        bench_inst, api_provider, access_token,
                        scan_tf=fo_sf["scan_tf"], bo_period=fo_sf["bo_period"],
                        max_back_days=cur_max_bd, force_fetch=should_fetch_fo,
                    )
                    if (use_candles and access_token)
                    else df_bench_scan
                )

                if fo_sf.get("use_stock_group", False):
                    _fo_opts = ["All F&O", "Selected Group"]
                    _fo_saved = st.session_state.get("_fo_scope_choice", "Selected Group")
                    opt_scope = st.radio(
                        "Options Scope",
                        options=_fo_opts,
                        index=_fo_opts.index(_fo_saved) if _fo_saved in _fo_opts else 1,
                        horizontal=True,
                        format_func=lambda x: f"Selected Group ({fo_sf['group_sel']})" if x == "Selected Group" else x,
                        on_change=lambda: st.session_state.__setitem__("_fo_scope_choice", st.session_state.get("fo_scope_radio_grp", "Selected Group")),
                        key="fo_scope_radio_grp",
                        label_visibility="collapsed",
                    )
                else:
                    opt_scope = "All F&O"
                use_group_scope = opt_scope == "Selected Group"
                if use_group_scope and fo_sf["group_sel"] != "All Groups":
                    grp_syms = set(_get_group_symbols(fo_sf["group_sel"]))
                    scoped_df = df_fo[df_fo["Symbol"].isin(grp_syms)].copy()
                else:
                    scoped_df = df_fo.copy()

                ms_raw = str(fo_sf.get("min_strike", "")).strip()
                if ms_raw and "StrikePrice" in scoped_df.columns:
                    try:
                        scoped_df = scoped_df[scoped_df["StrikePrice"] >= float(ms_raw)]
                    except ValueError:
                        pass
                ml_raw = str(fo_sf.get("max_lot", "")).strip()
                if ml_raw and "Lot Size" in scoped_df.columns:
                    try:
                        scoped_df = scoped_df[scoped_df["Lot Size"] <= float(ml_raw)]
                    except ValueError:
                        pass

                df_res = run_fo_qtrend_scan(
                    scoped_df, fo_sf, api_provider, access_token, ws_creds,
                    use_candles=use_candles, df_bench=df_bench_live,
                    fetch_live=should_fetch_fo,
                    auto_fetch_candles=True,
                )
                exp_str = target_exp.strftime("%d-%b-%Y") if target_exp is not None else ""

                key_field = _key_field(api_provider)
                loaded_c = st.session_state.get("_fo_candles", {})
                scoped_keys = scoped_df[key_field].dropna().unique().tolist()
                loaded_cnt = sum(1 for k in scoped_keys if k in loaded_c)
                missing_recs = [
                    rec for rec in scoped_df.to_dict("records")
                    if rec.get(key_field) and rec.get(key_field) not in loaded_c
                ]

                fc1, fc2 = st.columns([3.8, 2.2], vertical_alignment="center")
                missing_hint = (
                    f' · <span style="color:{THEME["kpi_blue"]};font-weight:600;">Click Retry to re-fetch {len(missing_recs)} missing contracts</span>'
                    if (access_token and missing_recs)
                    else ""
                )
                fc1.markdown(
                    f'<div class="qf-meta-row">'
                    f'<span>TF: <strong>{fo_sf["scan_tf"]}</strong> · '
                    f'BO ({fo_sf["bo_period"]}, ≥{fo_sf["bo_candle_size"]:.2f}% body) · '
                    f'Candles loaded: <strong>{loaded_cnt}/{len(scoped_keys)}</strong>{missing_hint}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if access_token and missing_recs and fc2.button(
                    f"⚡ Retry Missing Candles ({len(missing_recs)})",
                    key="fo_scan_candles_btn",
                    use_container_width=True,
                ):
                    bd_max = max(int(fo_sf["cr_back_days"]), int(fo_sf["st_cr_back_days"]))
                    merged_c = dict(st.session_state.get("_fo_candles", {}))
                    prog = st.progress(0.0, text=f"Loading option candles 0/{len(missing_recs)}...")
                    chunk_size = 20
                    for start_i in range(0, len(missing_recs), chunk_size):
                        batch_recs = missing_recs[start_i : start_i + chunk_size]
                        insts = [
                            {
                                "symbol": rec[key_field],
                                "upstox_key": rec["upstox_key"],
                                "definedge_key": rec["definedge_key"],
                                "aliceblue_key": rec.get("aliceblue_key", rec["definedge_key"]),
                            }
                            for rec in batch_recs
                        ]
                        cmap = fetch_candles_batch(
                            insts, access_token, provider=api_provider,
                            scan_tf=fo_sf["scan_tf"], bo_mode=fo_sf["bo_period"], max_back_days=bd_max,
                            use_disk_cache=False,
                        )
                        merged_c.update(cmap)
                        done = min(start_i + chunk_size, len(missing_recs))
                        prog.progress(done / len(missing_recs), text=f"Loading option candles {done}/{len(missing_recs)}...")
                    prog.empty()
                    st.session_state["_fo_candles"] = merged_c
                    st.rerun()

                popup_ctx_fo = {
                    "api_provider": api_provider,
                    "access_token": access_token,
                    "bench_inst": bench_inst,
                    "df_bench_scan": df_bench_live,
                    "candle_map": st.session_state.get("_fo_candles", {}),
                }
                layout_view = fo_sf.get("layout", "↔️ Split")
                if layout_view == "↔️ Split":
                    c1, c2 = st.columns(2)
                    with c1:
                        _render_styled_table(
                            "📈 Calls (CE)", df_res[df_res["OptionType"] == "CE"],
                            fo_sf, key_prefix="qt_fo_ce", include_fo_cols=True,
                            popup_ctx=popup_ctx_fo,
                        )
                    with c2:
                        _render_styled_table(
                            "📉 Puts (PE)", df_res[df_res["OptionType"] == "PE"],
                            fo_sf, key_prefix="qt_fo_pe", include_fo_cols=True,
                            popup_ctx=popup_ctx_fo,
                        )
                elif layout_view == "📈 CE Max":
                    _render_styled_table(
                        "📈 Calls (CE)", df_res[df_res["OptionType"] == "CE"],
                        fo_sf, key_prefix="qt_fo_ce", include_fo_cols=True,
                        popup_ctx=popup_ctx_fo,
                    )
                elif layout_view == "📉 PE Max":
                    _render_styled_table(
                        "📉 Puts (PE)", df_res[df_res["OptionType"] == "PE"],
                        fo_sf, key_prefix="qt_fo_pe", include_fo_cols=True,
                        popup_ctx=popup_ctx_fo,
                    )

            render_fo_tab()

# =====================================================================
# TAB 3: 🦅 HawkEye (CE | SPOT | PE)
# =====================================================================
with tab_he:
    if not is_he_tab:
        st.caption("Open the **🦅 HawkEye** tab to compare CE, SPOT & PE charts side by side.")
    elif not os.path.exists(FILES["FO_Bhavcopy"]):
        st.info("Fetch or upload '2. Options Bhavcopy (F&O)' in the sidebar to use HawkEye.")
    else:
        strike_file_he = FILES["Strike_Selection"] if os.path.exists(FILES["Strike_Selection"]) else None
        df_fo_he, _, _ = process_fo_bhavcopy(
            FILES["FO_Bhavcopy"], fo_json_df,
            target_expiry_index=target_expiry_idx,
            strike_bhav_file=strike_file_he,
            prev_bhav_file=None,
            bo_mode=sf["bo_period"],
        )
        if df_fo_he.empty:
            st.warning("No ATM option rows matched between F&O Bhavcopy and NSE.json.")
        else:
            @st.fragment(run_every=run_every)
            def render_hawkeye_tab() -> None:
                outer_ran_he = st.session_state.pop("_outer_ran_he", False)
                should_fetch_he = force_refresh or (not outer_ran_he) or (not st.session_state.get("_he_loaded_once", False))
                st.session_state["_he_loaded_once"] = True

                cur_sf = st.session_state.get("qt_filters", dict(DEFAULT_FILTERS))
                he_sf = dict(cur_sf, use_ltp_flt=False)
                cur_max_bd = max(int(he_sf["cr_back_days"]), int(he_sf["st_cr_back_days"]))
                df_bench_live = (
                    _ensure_benchmark_candles(
                        bench_inst, api_provider, access_token,
                        scan_tf=he_sf["scan_tf"], bo_period=he_sf["bo_period"],
                        max_back_days=cur_max_bd, force_fetch=should_fetch_he,
                    )
                    if (use_candles and access_token)
                    else df_bench_scan
                )

                if he_sf.get("use_stock_group", False):
                    _he_opts = ["All F&O", "Selected Group"]
                    _he_saved = st.session_state.get("_he_scope_choice", "Selected Group")
                    he_scope = st.radio(
                        "HawkEye Scope",
                        options=_he_opts,
                        index=_he_opts.index(_he_saved) if _he_saved in _he_opts else 1,
                        horizontal=True,
                        format_func=lambda x: f"Selected Group ({he_sf['group_sel']})" if x == "Selected Group" else x,
                        on_change=lambda: st.session_state.__setitem__("_he_scope_choice", st.session_state.get("he_scope_radio_grp", "Selected Group")),
                        key="he_scope_radio_grp",
                        label_visibility="collapsed",
                    )
                else:
                    he_scope = "All F&O"

                scoped_fo = df_fo_he.copy()
                if he_scope == "Selected Group" and he_sf["group_sel"] != "All Groups":
                    grp_syms = set(_get_group_symbols(he_sf["group_sel"]))
                    scoped_fo = scoped_fo[scoped_fo["Symbol"].isin(grp_syms)].copy()
                ms_raw = str(he_sf.get("min_strike", "")).strip()
                if ms_raw and "StrikePrice" in scoped_fo.columns:
                    try:
                        scoped_fo = scoped_fo[scoped_fo["StrikePrice"] >= float(ms_raw)]
                    except ValueError:
                        pass
                ml_raw = str(he_sf.get("max_lot", "")).strip()
                if ml_raw and "Lot Size" in scoped_fo.columns:
                    try:
                        scoped_fo = scoped_fo[scoped_fo["Lot Size"] <= float(ml_raw)]
                    except ValueError:
                        pass
                q_search = str(he_sf.get("search", "") or "").strip().upper()
                if q_search:
                    scoped_fo = scoped_fo[scoped_fo["Symbol"].astype(str).str.upper().str.contains(q_search, na=False)].copy()

                if scoped_fo.empty:
                    st.info("No F&O symbols match the current filters.")
                    return

                if not access_token:
                    st.warning(
                        f"🔐 Not logged in for today ({get_ist_now().strftime('%Y-%m-%d')}) — showing Bhavcopy EOD `% CHG`. "
                        f"Log in with **{api_provider}** in the left sidebar to load live CE / SPOT / PE hover charts."
                    )

                # 1) Load CE / PE data (reuses _fo_candles cache!)
                df_fo_res = run_fo_qtrend_scan(
                    scoped_fo, he_sf, api_provider, access_token, ws_creds,
                    use_candles=use_candles, df_bench=df_bench_live,
                    fetch_live=should_fetch_he,
                    auto_fetch_candles=True,
                )
                # 2) Load Spot data for the same underlying symbols (reuses _candles_stocks cache!)
                he_syms = sorted(scoped_fo["Symbol"].dropna().unique().tolist())
                he_spot_insts = resolve_stock_instruments(he_syms, eq_df, idx_df)
                cm_ohlc_he = extract_cm_ohlc_from_bhavcopy(FILES["CM_Bhavcopy"], bo_mode=he_sf["bo_period"])
                df_sp_res = run_equity_index_scan(
                    he_spot_insts, he_sf, api_provider, access_token, ws_creds,
                    use_candles=use_candles, cm_ohlc_map=cm_ohlc_he, df_bench=df_bench_live,
                    fetch_live=should_fetch_he, cache_label="stocks",
                    auto_fetch_candles=True,
                )

                key_field = _key_field(api_provider)
                fo_c_map = st.session_state.get("_fo_candles", {})
                sp_c_map = st.session_state.get("_candles_stocks", {})

                ce_by_sym: Dict[str, Dict[str, Any]] = {}
                pe_by_sym: Dict[str, Dict[str, Any]] = {}
                if not df_fo_res.empty:
                    for rec in df_fo_res.to_dict("records"):
                        sym = str(rec.get("Symbol", ""))
                        if not sym:
                            continue
                        if rec.get("OptionType") == "CE":
                            ce_by_sym[sym] = rec
                        elif rec.get("OptionType") == "PE":
                            pe_by_sym[sym] = rec

                sp_by_sym: Dict[str, Dict[str, Any]] = {}
                if not df_sp_res.empty:
                    for rec in df_sp_res.to_dict("records"):
                        sym = str(rec.get("Symbol", ""))
                        if sym:
                            sp_by_sym[sym] = rec

                combined: List[Dict[str, Any]] = []
                ce_ld = sp_ld = pe_ld = 0
                for sym in he_syms:
                    ce_r = ce_by_sym.get(sym, {})
                    pe_r = pe_by_sym.get(sym, {})
                    sp_r = sp_by_sym.get(sym, {})
                    ce_k = str(ce_r.get(key_field, "") or "")
                    pe_k = str(pe_r.get(key_field, "") or "")
                    if ce_k and ce_k in fo_c_map:
                        ce_ld += 1
                    if sym in sp_c_map:
                        sp_ld += 1
                    if pe_k and pe_k in fo_c_map:
                        pe_ld += 1
                    combined.append({
                        "sym": sym,
                        "ce_key": ce_k,
                        "ce_strike": ce_r.get("StrikePrice"),
                        "ce_ltp": ce_r.get("LTP"),
                        "ce_pct": ce_r.get("% CHG"),
                        "ce_tv": str(ce_r.get("Tradingview Scrip", "") or ""),
                        "ce_tp": str(ce_r.get("Trade Point Scrip", "") or ""),
                        "ce_brk": str(ce_r.get("Broker Scrip", "") or ""),
                        "sp_ltp": sp_r.get("LTP"),
                        "sp_pct": sp_r.get("% CHG"),
                        "sp_tv": str(sp_r.get("Tradingview Scrip", f"NSE:{sym},") or f"NSE:{sym},"),
                        "sp_tp": str(sp_r.get("Trade Point Scrip", f"{sym}-EQ") or f"{sym}-EQ"),
                        "sp_brk": str(sp_r.get("Broker Scrip", f"{sym} EQ") or f"{sym} EQ"),
                        "pe_key": pe_k,
                        "pe_strike": pe_r.get("StrikePrice"),
                        "pe_ltp": pe_r.get("LTP"),
                        "pe_pct": pe_r.get("% CHG"),
                        "pe_tv": str(pe_r.get("Tradingview Scrip", "") or ""),
                        "pe_tp": str(pe_r.get("Trade Point Scrip", "") or ""),
                        "pe_brk": str(pe_r.get("Broker Scrip", "") or ""),
                    })

                sort_opt = str(cur_sf.get("sort_by", "Percentage"))
                if sort_opt == "Alphabetical":
                    combined.sort(key=lambda r: r["sym"])
                elif sort_opt == "Price":
                    combined.sort(key=lambda r: float(r["sp_ltp"]) if (r["sp_ltp"] is not None and not np.isnan(r["sp_ltp"])) else -1e18, reverse=True)
                else:
                    combined.sort(key=lambda r: float(r["sp_pct"]) if (r["sp_pct"] is not None and not np.isnan(r["sp_pct"])) else -1e18, reverse=True)

                _he_ts = get_ist_now().strftime("%Y-%m-%d_%H-%M-%S")
                _he_csv_rows = [
                    {
                        "CE Strike": r.get("ce_strike"),
                        "CE LTP": r.get("ce_ltp"),
                        "CE % CHG": r.get("ce_pct"),
                        "Symbol": r.get("sym"),
                        "SPOT LTP": r.get("sp_ltp"),
                        "SPOT % CHG": r.get("sp_pct"),
                        "PE Strike": r.get("pe_strike"),
                        "PE LTP": r.get("pe_ltp"),
                        "PE % CHG": r.get("pe_pct"),
                    }
                    for r in combined
                ]
                _he_csv_bytes = pd.DataFrame(_he_csv_rows).to_csv(index=False).encode("utf-8") if _he_csv_rows else b""
                _tf_disp = f"{he_sf['scan_tf']}m" if str(he_sf["scan_tf"]).isdigit() else str(he_sf["scan_tf"])
                with st.container(horizontal=True, vertical_alignment="center", gap="small", key="hdr_row_qt_hawkeye"):
                    st.markdown(
                        f'<div class="qf-section-hdr qf-section-hdr-spot">'
                        f'<span>🦅 HawkEye (CE · SPOT · PE) · TF: {_tf_disp}</span>'
                        f'<span class="qf-count-pill qf-count-pill-spot">{len(combined)} symbols · Charts: CE {ce_ld} · SPOT {sp_ld} · PE {pe_ld}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                        width="stretch",
                    )
                    st.download_button(
                        "📥 CSV",
                        data=_he_csv_bytes,
                        file_name=f"qt_hawkeye_{_he_ts}.csv",
                        mime="text/csv",
                        key="dl_qt_hawkeye",
                        disabled=not _he_csv_rows,
                        help=f"Download as qt_hawkeye_{_he_ts}.csv",
                    )
                _render_hawkeye_table(combined, cur_sf, df_bench_live, fo_c_map, sp_c_map)

            render_hawkeye_tab()

# =====================================================================
# TAB 4: 📊 Interactive Chart Workbench (MomentumDesk Lightweight Charts)
# =====================================================================
with tab_ch:
    if not is_ch_tab:
        st.caption("Open the **📊 Chart** tab for the interactive 4-pane TradingView Lightweight Charts workbench.")
    else:
        cur_sf_ch = dict(st.session_state.get("qt_filters", dict(DEFAULT_FILTERS)))
        sp_c_ch = st.session_state.get("_candles_stocks", {}) or {}
        idx_c_ch = st.session_state.get("_candles_indices", {}) or {}
        fo_c_ch = st.session_state.get("_fo_candles", {}) or {}
        scan_tf_ch = str(cur_sf_ch.get("scan_tf", "5"))
        htf_tf_ch = str(cur_sf_ch.get("htf_tf", "15"))

        # Collect all available instruments from loaded caches (plus NIFTY benchmark)
        _wb_entries: Dict[str, Tuple[str, pd.DataFrame, str]] = {}
        if df_bench_scan is not None and not df_bench_scan.empty:
            _wb_entries["NIFTY (Benchmark)"] = ("NSE:NIFTY", df_bench_scan, "idx")
        for s_k, df_v in sorted(idx_c_ch.items()):
            if df_v is not None and not df_v.empty:
                _wb_entries[f"{s_k} (Index)"] = (f"NSE:{s_k}", df_v, "idx")
        for s_k, df_v in sorted(sp_c_ch.items()):
            if df_v is not None and not df_v.empty:
                _wb_entries[s_k] = (f"NSE:{s_k}", df_v, "spot")
        # Map F&O candle keys to friendly option labels if F&O bhavcopy is available
        _fo_label_map: Dict[str, str] = {}
        if os.path.exists(FILES["FO_Bhavcopy"]) and not fo_json_df.empty:
            try:
                _df_fo_wb, _, _ = process_fo_bhavcopy(
                    FILES["FO_Bhavcopy"], fo_json_df,
                    target_expiry_index=target_expiry_idx,
                    strike_bhav_file=FILES["Strike_Selection"] if os.path.exists(FILES["Strike_Selection"]) else None,
                    prev_bhav_file=None,
                    bo_mode=cur_sf_ch["bo_period"],
                )
                kf_wb = _key_field(api_provider)
                for _fr in _df_fo_wb.to_dict("records"):
                    fk = str(_fr.get(kf_wb, "") or "")
                    if fk:
                        _fo_label_map[fk] = str(_fr.get("Tradingview Scrip", "") or "").rstrip(",") or f"{_fr.get('Symbol','')} {_fr.get('StrikePrice','')} {_fr.get('OptionType','')}"
            except Exception:
                pass
        for f_k, df_v in sorted(fo_c_ch.items()):
            if df_v is not None and not df_v.empty:
                f_lbl = _fo_label_map.get(f_k, f_k)
                _wb_entries[f"{f_lbl} (F&O)"] = (f_lbl, df_v, "fo")

        # Fallback: also allow loading directly from disk cache if user opened Chart tab first!
        if not _wb_entries:
            _disk_dir = os.path.join("data", "candle_cache", api_provider.lower(), scan_tf_ch)
            if os.path.isdir(_disk_dir):
                for _fn in sorted(os.listdir(_disk_dir))[:80]:
                    if not _fn.endswith(".pkl"):
                        continue
                    _clean_k = _fn[:-4]
                    try:
                        import pickle as _pkl
                        with open(os.path.join(_disk_dir, _fn), "rb") as _pf:
                            _obj = _pkl.load(_pf)
                        _ddf = _obj.get("df") if isinstance(_obj, dict) else None
                        if _ddf is not None and not _ddf.empty:
                            _disp_l = _clean_k.replace("NSE_EQ_", "").replace("NSE_INDEX_", "").replace("_", " ")
                            _wb_entries[_disp_l] = (f"NSE:{_disp_l}", _ddf, "spot")
                    except Exception:
                        pass

        if not _wb_entries:
            st.info("Open **Options**, **Spot**, or **HawkEye** first to load candles — then switch to **📊 Chart** for the interactive 4-pane TradingView chart workbench.")
        else:
            all_lbls = list(_wb_entries.keys())
            wb_q = str(cur_sf_ch.get("search", "") or "").strip().upper()
            if wb_q:
                filt_lbls = [l for l in all_lbls if wb_q in l.upper()]
                if filt_lbls:
                    all_lbls = filt_lbls

            wp1, wp2, wp3 = st.columns([2.2, 1.3, 1.2], vertical_alignment="center")
            pick_lbl = wp1.selectbox("Instrument", all_lbls, index=0, key="qt_wb_pick")
            _tf_choices = [scan_tf_ch] + ([htf_tf_ch] if htf_tf_ch != scan_tf_ch else [])
            _wb_tf_sel = wp2.radio(
                "Timeframe",
                options=_tf_choices,
                horizontal=True,
                format_func=lambda x: f"{x}m" if str(x).isdigit() else str(x),
                key="qt_wb_tf_sel",
            )
            wb_cloud = wp3.checkbox(
                "ST Fill Cloud",
                value=bool(cur_sf_ch.get("hc_show_cloud", False)),
                key="qt_wb_cloud_chk",
            )

            tv_sym_raw, df_src_wb, wb_kind = _wb_entries[pick_lbl]
            _can_res_wb = (
                scan_tf_ch != "D" and _wb_tf_sel != "D"
                and int(_wb_tf_sel) >= int(scan_tf_ch) and (int(_wb_tf_sel) % int(scan_tf_ch) == 0)
            )
            if _wb_tf_sel == scan_tf_ch:
                df_plot_wb = df_src_wb
                df_b_wb = df_bench_scan
            elif _can_res_wb:
                df_plot_wb = fast_resample_ohlcv(df_src_wb, _wb_tf_sel)
                df_b_wb = fast_resample_ohlcv(df_bench_scan, _wb_tf_sel) if (df_bench_scan is not None and not df_bench_scan.empty) else None
            else:
                df_plot_wb = df_src_wb
                df_b_wb = df_bench_scan

            _wb_cache = st.session_state.setdefault("_wb_cache", {})
            if len(_wb_cache) > 60:
                _wb_cache.clear()
            _wb_sig = (
                pick_lbl, _wb_tf_sel, len(df_plot_wb),
                int(df_plot_wb["timestamp"].iloc[-1].timestamp()),
                round(float(df_plot_wb["close"].iloc[-1]), 2),
                int(df_b_wb["timestamp"].iloc[-1].timestamp()) if (df_b_wb is not None and not df_b_wb.empty) else 0,
            )
            if _wb_sig in _wb_cache:
                wb_payload = _wb_cache[_wb_sig]
            else:
                _b_ts = _ts_to_epoch_ns(df_b_wb["timestamp"]) if (df_b_wb is not None and not df_b_wb.empty) else None
                _b_cl = df_b_wb["close"].to_numpy(dtype=float) if (df_b_wb is not None and not df_b_wb.empty) else None
                wb_payload = build_workbench_chart_data(df_plot_wb, _b_ts, _b_cl, tf_label=_wb_tf_sel, max_bars=320)
                _wb_cache[_wb_sig] = wb_payload

            tv_url_wb = f"https://in.tradingview.com/chart/?symbol={tv_sym_raw}&interval={_wb_tf_sel}"
            wc_col, ws_col = st.columns([3.0, 1.0], gap="medium")
            with wc_col:
                wb_html, wb_h = _build_qt_lwc_html(
                    sym_label=pick_lbl.replace(" (Index)", "").replace(" (Benchmark)", "").replace(" (F&O)", ""),
                    payload=wb_payload,
                    tv_url=tv_url_wb,
                    show_cloud=wb_cloud,
                    show_rsi=bool(cur_sf_ch.get("hc_show_rsi", True)),
                    show_obv=bool(cur_sf_ch.get("hc_show_obv", True)),
                    show_rs=bool(cur_sf_ch.get("hc_show_rs", True)),
                    show_price_line=bool(cur_sf_ch.get("hc_show_price_line", True)),
                    dark=(THEME_MODE == "dark"),
                )
                st.iframe(wb_html, width="stretch", height=wb_h)

            with ws_col:
                if wb_payload:
                    _t = THEME
                    _st_s = wb_payload["st_state"]
                    _st_lbl = "BOTH BULL ▲" if _st_s == 1 else ("BOTH BEAR ▼" if _st_s == -1 else "MIXED —")
                    _st_bg = _t["green_bg"] if _st_s == 1 else (_t["red_bg"] if _st_s == -1 else _t["gray_bg"])
                    _st_fg = _t["kpi_green"] if _st_s == 1 else (_t["kpi_red"] if _st_s == -1 else _t["muted"])
                    _pct = wb_payload["pct_chg"]
                    _pct_fg = _t["kpi_green"] if _pct >= 0 else _t["kpi_red"]
                    _d3 = wb_payload["st3_diff_pct"]
                    _d1 = wb_payload["st1_diff_pct"]
                    _r = wb_payload["rsi"]
                    _r_fg = _t["kpi_green"] if _r > 50 else _t["kpi_red"]
                    _o_fg = _t["kpi_green"] if wb_payload["obv_bull"] else _t["kpi_red"]
                    _rs_fg = _t["kpi_green"] if wb_payload["rs_bull"] else _t["kpi_red"]
                    _d3_s = f"{_d3:+.2f}%" if _d3 is not None else "—"
                    _d1_s = f"{_d1:+.2f}%" if _d1 is not None else "—"
                    _d3_fg = (_t["kpi_green"] if _d3 >= 0 else _t["kpi_red"]) if _d3 is not None else _t["muted"]
                    _d1_fg = (_t["kpi_green"] if _d1 >= 0 else _t["kpi_red"]) if _d1 is not None else _t["muted"]
                    st.markdown(
                        f'<div style="border:1px solid {_t["border"]};border-radius:10px;background:{_t["surface"]};padding:12px 14px;font-size:12.5px;line-height:1.55;">'
                        f'<div style="font-size:13.5px;font-weight:800;margin-bottom:4px;">{html_lib.escape(tv_sym_raw)}</div>'
                        f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">'
                        f'<span style="font-size:18px;font-weight:800;">₹{wb_payload["last_c"]:,.2f}</span>'
                        f'<span style="font-weight:800;color:{_pct_fg};">{_pct:+.2f}%</span></div>'
                        f'<div style="text-align:center;font-weight:800;font-size:11.5px;padding:4px 8px;border-radius:6px;background:{_st_bg};color:{_st_fg};margin-bottom:10px;">{_st_lbl}</div>'
                        f'<div style="display:flex;justify-content:space-between;border-top:1px solid {_t["border"]};padding:4px 0;"><span>ST (10,3)</span><b>{wb_payload["s3"] if wb_payload["s3"] is not None else "—"} <span style="color:{_d3_fg};">({_d3_s})</span></b></div>'
                        f'<div style="display:flex;justify-content:space-between;border-top:1px solid {_t["border"]};padding:4px 0;"><span>ST (10,1)</span><b>{wb_payload["s1"] if wb_payload["s1"] is not None else "—"} <span style="color:{_d1_fg};">({_d1_s})</span></b></div>'
                        f'<div style="display:flex;justify-content:space-between;border-top:1px solid {_t["border"]};padding:4px 0;"><span>RSI (21)</span><b style="color:{_r_fg};">{_r:.2f}</b></div>'
                        f'<div style="display:flex;justify-content:space-between;border-top:1px solid {_t["border"]};padding:4px 0;"><span>OBV (50)</span><b style="color:{_o_fg};">{wb_payload["obv_t"]}</b></div>'
                        f'<div style="display:flex;justify-content:space-between;border-top:1px solid {_t["border"]};padding:4px 0;"><span>RS / NIFTY</span><b style="color:{_rs_fg};">{wb_payload["rs"]:.4f}</b></div>'
                        f'<a href="{tv_url_wb}" target="_blank" rel="noopener noreferrer" style="display:block;text-align:center;margin-top:10px;padding:6px 10px;border-radius:7px;background:#2563eb;color:#ffffff;font-weight:700;text-decoration:none;font-size:12px;">Open in TradingView ↗</a>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
