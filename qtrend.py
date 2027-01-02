"""Quad Trend (Q-Trend Scanner v2.0) calculation engine ported from Pine Script v6."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))

# Core indicator parameters matching Q-Trend.txt
ST_LEN = 10
ST_MULT_FAST = 1.0
ST_MULT_SLOW = 3.0
RSI_LEN = 21
RSI_LEVEL = 50.0
OBV_SMA_LEN = 50
RS_SMA_LEN = 50

SCAN_TF_OPTIONS = ["2", "3", "5", "10", "15", "30", "60", "D"]
HTF_OPTIONS = ["2", "3", "5", "10", "15", "30", "60", "D"]
PERIOD_OPTIONS = ["PD", "PW", "PM"]
SORT_OPTIONS = [
    "Percentage",
    "Alphabetical",
    "Price",
    "RSI",
    "OBV",
    "Diff ST",
    "T-Zero",
    "DX-Trend",
    "BO",
]

# All 15 stock groups from Q-Trend.txt (typos cleaned: BAJAJ-AUTO, PERSISTENT, PSE deduped)
STOCK_GROUPS: Dict[str, List[str]] = {
    "High Alpha 1": [
        "ABB", "ADANIENT", "ADANIPORTS", "ALKEM", "ANGELONE", "AUROPHARMA",
        "BAJAJFINSV", "BHARTIARTL", "BOSCHLTD", "BSE", "CAMS", "COFORGE",
        "DMART", "HAL", "HDFCAMC", "INDIGO", "M&M", "MANKIND", "MPHASIS", "NAUKRI",
    ],
    "High Alpha 2": [
        "OFSS", "PAYTM", "POLICYBZR", "POLYCAB", "SIEMENS", "TATAELXSI",
        "TIINDIA", "TRENT", "ASTRAL", "BAJAJ-AUTO", "BDL", "DIXON",
        "EICHERMOT", "HEROMOTOCO", "KEI", "MAZDOCK", "MCX", "MUTHOOTFIN",
        "SUNPHARMA", "TVSMOTOR",
    ],
    "Banks": [
        "ICICIBANK", "AXISBANK", "SBIN", "HDFCBANK", "AUBANK", "INDUSINDBK",
        "INDIANB", "KOTAKBANK", "RBLBANK", "FEDERALBNK", "BANKBARODA",
        "UNIONBANK", "CANBK", "PNB", "IDFCFIRSTB", "BANKINDIA", "BANDHANBNK",
    ],
    "IT": [
        "COFORGE", "TECHM", "HCLTECH", "INFY", "WIPRO", "OFSS", "PERSISTENT",
        "LTM", "MPHASIS", "TCS", "POLICYBZR", "CAMS", "KPITTECH",
    ],
    "Auto": [
        "BOSCHLTD", "MARUTI", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO",
        "TVSMOTOR", "TIINDIA", "M&M", "BHARATFORG", "UNOMINDA", "SONACOMS",
        "EXIDEIND", "TMPV", "ASHOKLEY", "MOTHERSON", "FORCEMOT", "HYUNDAI",
    ],
    "Healthcare": [
        "APOLLOHOSP", "DIVISLAB", "ALKEM", "MANKIND", "LUPIN", "GLENMARK",
        "SUNPHARMA", "AUROPHARMA", "LAURUSLABS", "CIPLA", "DRREDDY",
        "ZYDUSLIFE", "TORNTPHARM", "MAXHEALTH", "FORTIS", "BIOCON",
    ],
    "Finance": [
        "CHOLAFIN", "BAJAJFINSV", "BAJFINANCE", "SBILIFE", "HDFCLIFE",
        "LICHSGFIN", "PFC", "SHRIRAMFIN", "BSE", "MUTHOOTFIN", "ICICIGI",
        "MFSL", "SBICARD", "RECLTD", "MCX", "NUVAMA", "CDSL", "LTF",
        "JIOFIN", "ABCAPITAL", "MANAPPURAM", "360ONE",
    ],
    "Realty": [
        "PHOENIXLTD", "GODREJPROP", "OBEROIRLTY", "LODHA", "PRESTIGE", "DLF",
    ],
    "Metal": [
        "APLAPOLLO", "JSWSTEEL", "JINDALSTEL", "HINDALCO", "VEDL",
        "ADANIENT", "HINDZINC", "NATIONALUM", "TATASTEEL", "SAIL",
    ],
    "Energy": [
        "POWERINDIA", "ABB", "GVT&D", "SIEMENS", "ADANIENSOL", "RELIANCE",
        "CGPOWER", "JSWENERGY", "COALINDIA", "BHEL", "ADANIGREEN", "OIL",
        "HINDPETRO", "TATAPOWER", "NTPC", "BPCL", "PETRONET", "ONGC",
        "ADANIPOWER", "GAIL", "SOLARINDS", "WAAREEENER",
    ],
    "PSE": [
        "BEL", "COALINDIA", "COCHINSHIP", "NBCC", "NHPC", "NTPC", "OIL",
        "ONGC", "POWERGRID", "HAL", "CONCOR", "BHEL", "IRFC", "RVNL",
        "IOC", "BDL", "IREDA",
    ],
    "FMCG": [
        "BRITANNIA", "COLPAL", "DABUR", "GODREJCP", "HINDUNILVR", "ITC",
        "MARICO", "NESTLEIND", "TATACONSUM", "UNITDSPR", "VBL", "RADICO",
        "PATANJALI",
    ],
    "Service": [
        "DMART", "BHARTIARTL", "ADANIPORTS", "NAUKRI", "INDIGO", "INDHOTEL",
        "ETERNAL", "SWIGGY",
    ],
    "Infra": [
        "GRASIM", "MAZDOCK", "DALBHARAT", "UPL", "ULTRACEMCO", "SHREECEM",
        "PIIND", "AMBUJACEM", "LT", "CUMMINSIND", "ADANIPORTS", "INDUSTOWER",
        "POLYCAB",
    ],
    "Consumer Durables": [
        "DIXON", "AMBER", "TITAN", "HAVELLS", "VOLTAS", "BLUESTARCO",
        "PGEL", "KALYANKJIL", "CROMPTON", "PAGEIND", "KEI", "KAYNES",
        "SUPREMEIND", "TRENT", "ASIANPAINT", "ASTRAL", "PIDILITIND", "SRF",
    ],
}

# All 13 NSE Sector Indices from Q-Trend.txt + alias mappings for Upstox NSE.json
SECTOR_INDICES: List[Dict[str, Any]] = [
    {"display": "BANKNIFTY", "aliases": ["BANKNIFTY", "NIFTY BANK"]},
    {"display": "CNXIT", "aliases": ["NIFTY IT", "CNXIT"]},
    {"display": "CNXAUTO", "aliases": ["NIFTY AUTO", "CNXAUTO"]},
    {"display": "NIFTY_HEALTHCARE", "aliases": ["NIFTY HEALTHCARE", "NIFTY HEALTHCARE INDEX"]},
    {"display": "CNXFINANCE", "aliases": ["FINNIFTY", "NIFTY FIN SERVICE", "CNXFINANCE"]},
    {"display": "CNXREALTY", "aliases": ["NIFTY REALTY", "CNXREALTY"]},
    {"display": "CNXMETAL", "aliases": ["NIFTY METAL", "CNXMETAL"]},
    {"display": "CNXENERGY", "aliases": ["NIFTY ENERGY", "CNXENERGY"]},
    {"display": "CNXINFRA", "aliases": ["NIFTY INFRA", "CNXINFRA"]},
    {"display": "CNXSERVICE", "aliases": ["NIFTY SERV SECTOR", "CNXSERVICE"]},
    {"display": "NIFTY_CONSR_DURBL", "aliases": ["NIFTY CONSR DURBL", "NIFTY CONSR DURABLES"]},
    {"display": "CNXFMCG", "aliases": ["NIFTY FMCG", "CNXFMCG"]},
    {"display": "CNXPSE", "aliases": ["NIFTY PSE", "CNXPSE"]},
]

BENCHMARK_ALIASES: List[str] = ["NIFTY", "NIFTY 50", "NIFTY50"]

SYMBOL_ALIASES: Dict[str, List[str]] = {
    "BAJAJ-AUTO": ["BAJAJ-AUTO", "BAJAJ_AUTO"],
    "BAJAJ_AUTO": ["BAJAJ-AUTO", "BAJAJ_AUTO"],
    "LTM": ["LTM", "LTIM"],
    "TMPV": ["TMPV", "TATAMOTORS"],
    "ETERNAL": ["ETERNAL", "ZOMATO"],
    "GVT&D": ["GVT&D", "GET&D"],
    "M&M": ["M&M"],
}


# =====================================================================
# PINE SCRIPT v6 INDICATOR MATH (Exact Wilder RMA, ATR, ST, RSI, OBV, RS)
# =====================================================================
import math


def compute_rma(values: np.ndarray, length: int) -> np.ndarray:
    """TradingView ta.rma (Wilder's moving average, SMA-seeded) using fast Python float loop."""
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n < length or length <= 0:
        return out

    vals = values.tolist()
    run = 0
    seed_idx = -1
    isnan = math.isnan
    for i in range(n):
        if not isnan(vals[i]):
            run += 1
            if run == length:
                seed_idx = i
                break
        else:
            run = 0

    if seed_idx == -1:
        return out

    alpha = 1.0 / float(length)
    one_m_a = 1.0 - alpha
    res = [math.nan] * n
    s = 0.0
    for j in range(seed_idx - length + 1, seed_idx + 1):
        s += vals[j]
    prev = s / float(length)
    res[seed_idx] = prev
    for i in range(seed_idx + 1, n):
        v = vals[i]
        if not isnan(v):
            prev = alpha * v + one_m_a * prev
        res[i] = prev
    return np.asarray(res, dtype=float)


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = ST_LEN) -> np.ndarray:
    """TradingView ta.atr (Wilder's RMA of True Range)."""
    n = len(close)
    if n == 0:
        return np.array([], dtype=float)
    tr = np.full(n, np.nan, dtype=float)
    tr[0] = high[0] - low[0]
    if n > 1:
        hl = high[1:] - low[1:]
        hc = np.abs(high[1:] - close[:-1])
        lc = np.abs(low[1:] - close[:-1])
        tr[1:] = np.maximum(hl, np.maximum(hc, lc))
    return compute_rma(tr, length)


def _compute_supertrend_from_atr(
    hl2: np.ndarray, close: np.ndarray, atr: np.ndarray, factor: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast pure-Python float-list ta.supertrend using precomputed ATR."""
    n = len(close)
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=int)
    atr_l = atr.tolist()
    bu_l = (hl2 + factor * atr).tolist()
    bl_l = (hl2 - factor * atr).tolist()
    c_l = close.tolist()
    isnan = math.isnan

    st_l = [math.nan] * n
    dir_l = [1] * n
    prev_ub = math.nan
    prev_lb = math.nan
    prev_dir = 1
    seeded = False

    for i in range(n):
        if isnan(atr_l[i]):
            dir_l[i] = prev_dir
            continue
        bu = bu_l[i]
        bl = bl_l[i]
        if not seeded:
            prev_ub = bu
            prev_lb = bl
            prev_dir = 1
            seeded = True
        else:
            prev_c = c_l[i - 1]
            ub = bu if (bu < prev_ub or prev_c > prev_ub) else prev_ub
            lb = bl if (bl > prev_lb or prev_c < prev_lb) else prev_lb
            ci = c_l[i]
            if prev_dir == -1 and ci < lb:
                prev_dir = 1
            elif prev_dir == 1 and ci > ub:
                prev_dir = -1
            prev_ub = ub
            prev_lb = lb
        dir_l[i] = prev_dir
        st_l[i] = prev_lb if prev_dir == -1 else prev_ub

    return np.asarray(st_l, dtype=float), np.asarray(dir_l, dtype=int)


def compute_supertrend(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, factor: float, atr_period: int = ST_LEN
) -> Tuple[np.ndarray, np.ndarray]:
    """TradingView ta.supertrend(factor, atrPeriod).

    Returns (st_val, direction) where:
      - direction == -1 means UPTREND / BULL (price above Supertrend)
      - direction ==  1 means DOWNTREND / BEAR (price below Supertrend)
    """
    n = len(close)
    if n == 0:
        return np.full(0, np.nan, dtype=float), np.ones(0, dtype=int)
    atr = compute_atr(high, low, close, atr_period)
    hl2 = (high + low) * 0.5
    return _compute_supertrend_from_atr(hl2, close, atr, factor)


def compute_rsi(close: np.ndarray, length: int = RSI_LEN) -> np.ndarray:
    """TradingView ta.rsi(close, length)."""
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n <= length:
        return out

    delta = np.full(n, np.nan, dtype=float)
    delta[1:] = np.diff(close)
    gain = np.where(np.isnan(delta), np.nan, np.maximum(delta, 0.0))
    loss = np.where(np.isnan(delta), np.nan, np.maximum(-delta, 0.0))

    avg_gain = compute_rma(gain, length)
    avg_loss = compute_rma(loss, length)

    for i in range(n):
        ag = avg_gain[i]
        al = avg_loss[i]
        if np.isnan(ag) or np.isnan(al):
            continue
        if al == 0.0:
            out[i] = 100.0 if ag > 0.0 else 50.0
        else:
            rs = ag / al
            out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def compute_sma(values: np.ndarray, length: int) -> np.ndarray:
    """Rolling simple moving average (returns NaN until length bars available)."""
    if len(values) == 0:
        return np.array([], dtype=float)
    return pd.Series(values, dtype=float).rolling(window=length, min_periods=length).mean().to_numpy()


def compute_obv(close: np.ndarray, volume: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
    """TradingView OBV = ta.cum(nz(math.sign(ta.change(close)), 0) * nz(volume, 0))."""
    n = len(close)
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=float), False
    vol = np.nan_to_num(volume.astype(float), nan=0.0)
    has_vol = bool(np.sum(vol) > 0.0)
    chg = np.zeros(n, dtype=float)
    if n > 1:
        chg[1:] = np.sign(np.diff(close))
    obv = np.cumsum(chg * vol)
    obv_sma = compute_sma(obv, OBV_SMA_LEN)
    return obv, obv_sma, has_vol


def _normalize_candles(df_candles: pd.DataFrame) -> pd.DataFrame:
    """Normalize candle DataFrame to sorted IST columns: timestamp, open, high, low, close, volume."""
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    if df_candles is None or df_candles.empty:
        return pd.DataFrame(columns=cols)
    df = df_candles.copy()
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(IST)
    else:
        ts = ts.dt.tz_convert(IST)
    df["timestamp"] = ts
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    else:
        df["volume"] = 0.0
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    return df[cols]


def _ts_to_epoch_ns(ts_series: pd.Series) -> np.ndarray:
    """Convert any pandas datetime Series (s/ms/us/ns, naive or tz-aware) to UTC epoch nanoseconds."""
    if len(ts_series) == 0:
        return np.array([], dtype=np.int64)
    if not pd.api.types.is_datetime64_any_dtype(ts_series.dtype):
        ts_series = pd.to_datetime(ts_series)
    return ts_series.dt.as_unit("ns").astype("int64").to_numpy()


def _align_benchmark_close(ts_series: pd.Series, df_bench: Optional[pd.DataFrame]) -> np.ndarray:
    """Align benchmark (NSE:NIFTY) close prices to a symbol's timestamps (asof backward via searchsorted)."""
    n = len(ts_series)
    if df_bench is None or df_bench.empty or n == 0:
        return np.full(n, np.nan, dtype=float)
    b_ts_ns = _ts_to_epoch_ns(df_bench["timestamp"])
    b_c = df_bench["close"].to_numpy(dtype=float)
    if len(b_ts_ns) == 0:
        return np.full(n, np.nan, dtype=float)
    if len(b_ts_ns) > 1 and np.any(b_ts_ns[1:] < b_ts_ns[:-1]):
        order = np.argsort(b_ts_ns)
        b_ts_ns = b_ts_ns[order]
        b_c = b_c[order]
    s_ts_ns = _ts_to_epoch_ns(ts_series)
    idx = np.searchsorted(b_ts_ns, s_ts_ns, side="right") - 1
    out = np.full(n, np.nan, dtype=float)
    valid = idx >= 0
    if np.any(valid):
        out[valid] = b_c[idx[valid]]
    return out


def fast_resample_ohlcv(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    """Ultra-fast vectorized numpy OHLCV resample aligned to 09:15 IST regular session."""
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    if target_tf == "D":
        # Fast daily aggregation via epoch-day bucket in IST (+05:30 = 19800s)
        ts_ns = _ts_to_epoch_ns(df["timestamp"])
        day_id = (ts_ns // 1_000_000_000 + 19800) // 86400
        _, starts = np.unique(day_id, return_index=True)
        o = df["open"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)
        v = df["volume"].to_numpy(dtype=float) if "volume" in df.columns else np.zeros(len(o), dtype=float)
        ends = np.r_[starts[1:], len(o)] - 1
        b_ts = pd.to_datetime((day_id[starts] * 86400 - 19800) * 1_000_000_000, utc=True).tz_convert(IST)
        return pd.DataFrame({
            "timestamp": b_ts,
            "open": o[starts],
            "high": np.maximum.reduceat(h, starts),
            "low": np.minimum.reduceat(l, starts),
            "close": c[ends],
            "volume": np.add.reduceat(np.nan_to_num(v, nan=0.0), starts),
        })

    tf_sec = int(target_tf) * 60
    ts_ns = _ts_to_epoch_ns(df["timestamp"])
    ts_sec = ts_ns // 1_000_000_000
    ist_sec = ts_sec + 19800
    sec_in_day = ist_sec % 86400
    # Regular NSE session: 09:15:00 (33300s) .. 15:29:59 (55799s)
    mask = (sec_in_day >= 33300) & (sec_in_day <= 55799)
    if not np.all(mask):
        ts_sec = ts_sec[mask]
        ist_sec = ist_sec[mask]
        sec_in_day = sec_in_day[mask]
        o = df["open"].to_numpy(dtype=float)[mask]
        h = df["high"].to_numpy(dtype=float)[mask]
        l = df["low"].to_numpy(dtype=float)[mask]
        c = df["close"].to_numpy(dtype=float)[mask]
        v = (df["volume"].to_numpy(dtype=float) if "volume" in df.columns else np.zeros(len(mask), dtype=float))[mask]
    else:
        o = df["open"].to_numpy(dtype=float)
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)
        v = df["volume"].to_numpy(dtype=float) if "volume" in df.columns else np.zeros(len(o), dtype=float)

    if len(o) == 0:
        return pd.DataFrame(columns=cols)

    day_id = ist_sec // 86400
    bucket_in_day = (sec_in_day - 33300) // tf_sec
    bucket_key = day_id * 1000 + bucket_in_day
    # Input from broker cache is already sorted by timestamp; guard just in case
    if len(bucket_key) > 1 and np.any(bucket_key[1:] < bucket_key[:-1]):
        order = np.argsort(bucket_key, kind="mergesort")
        bucket_key = bucket_key[order]
        day_id = day_id[order]
        bucket_in_day = bucket_in_day[order]
        o, h, l, c, v = o[order], h[order], l[order], c[order], v[order]

    change = np.empty(len(bucket_key), dtype=bool)
    change[0] = True
    change[1:] = bucket_key[1:] != bucket_key[:-1]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], len(bucket_key)] - 1
    b_ist_sec = day_id[starts] * 86400 + 33300 + bucket_in_day[starts] * tf_sec
    b_ts = pd.to_datetime((b_ist_sec - 19800) * 1_000_000_000, utc=True).tz_convert(IST)
    return pd.DataFrame({
        "timestamp": b_ts,
        "open": o[starts],
        "high": np.maximum.reduceat(h, starts),
        "low": np.minimum.reduceat(l, starts),
        "close": c[ends],
        "volume": np.add.reduceat(np.nan_to_num(v, nan=0.0), starts),
    })


def compute_vt_metrics_fast(
    df_in: Optional[pd.DataFrame],
    bench_ts_ns: Optional[np.ndarray],
    bench_close: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Zero-copy fast Value Table metrics using pre-indexed numpy benchmark arrays."""
    if df_in is None or df_in.empty:
        return {"ok": False}
    h = df_in["high"].to_numpy(dtype=float)
    l = df_in["low"].to_numpy(dtype=float)
    c = df_in["close"].to_numpy(dtype=float)
    v = df_in["volume"].to_numpy(dtype=float) if "volume" in df_in.columns else np.zeros(len(c), dtype=float)

    st1_v, st1_dir = compute_supertrend(h, l, c, ST_MULT_FAST, ST_LEN)
    st3_v, st3_dir = compute_supertrend(h, l, c, ST_MULT_SLOW, ST_LEN)
    rsi = compute_rsi(c, RSI_LEN)
    obv, obv50, has_vol = compute_obv(c, v)

    if bench_ts_ns is not None and bench_close is not None and len(bench_ts_ns) > 0:
        s_ts_ns = _ts_to_epoch_ns(df_in["timestamp"])
        idx = np.searchsorted(bench_ts_ns, s_ts_ns, side="right") - 1
        b_close = np.full(len(c), np.nan, dtype=float)
        valid = idx >= 0
        if np.any(valid):
            b_close[valid] = bench_close[idx[valid]]
        rs = np.where((~np.isnan(b_close)) & (b_close != 0), c / b_close, 1.0)
    else:
        rs = np.ones(len(c), dtype=float)
    rs50 = compute_sma(rs, RS_SMA_LEN)

    t1 = 1 if st3_dir[-1] == -1 else -1
    t2 = 1 if st1_dir[-1] == -1 else -1
    st_state = 1 if (t1 == 1 and t2 == 1) else (-1 if (t1 == -1 and t2 == -1) else 0)
    last_rsi = 50.0 if np.isnan(rsi[-1]) else float(rsi[-1])
    last_obv = 0.0 if np.isnan(obv[-1]) else float(obv[-1])
    last_obv50 = 0.0 if np.isnan(obv50[-1]) else float(obv50[-1])
    last_rs = 1.0 if np.isnan(rs[-1]) else float(rs[-1])
    last_rs50 = 1.0 if np.isnan(rs50[-1]) else float(rs50[-1])
    st1_last = float(st1_v[-1]) if not np.isnan(st1_v[-1]) else np.nan
    st3_last = float(st3_v[-1]) if not np.isnan(st3_v[-1]) else np.nan
    last_c = float(c[-1]) if len(c) else np.nan

    return {
        "ok": True,
        "st_text": "Bull" if t1 == 1 else "Bear",
        "st_state": st_state,
        "st1_val": round(st1_last, 2) if not np.isnan(st1_last) else np.nan,
        "st3_val": round(st3_last, 2) if not np.isnan(st3_last) else np.nan,
        "st1_diff_pct": round(((last_c - st1_last) / st1_last) * 100.0, 2) if (not np.isnan(st1_last) and st1_last != 0 and not np.isnan(last_c)) else np.nan,
        "st3_diff_pct": round(((last_c - st3_last) / st3_last) * 100.0, 2) if (not np.isnan(st3_last) and st3_last != 0 and not np.isnan(last_c)) else np.nan,
        "rsi_val": round(last_rsi, 2),
        "rsi_text": f"Bull ({last_rsi:.2f})" if last_rsi > RSI_LEVEL else f"Bear ({last_rsi:.2f})",
        "rsi_bull": last_rsi > RSI_LEVEL,
        "obv_val": last_obv,
        "obv_bull": (last_obv > last_obv50) if has_vol else True,
        "obv_text": format_obv_value(last_obv, last_obv50) if has_vol else "N/A (No Vol)",
        "has_vol": has_vol,
        "rs_val": round(last_rs, 4),
        "rs_bull": last_rs > last_rs50,
        "rs_text": f"Bull ({last_rs:.4f})" if last_rs > last_rs50 else f"Bear ({last_rs:.4f})",
    }


def _period_key(dt: datetime, mode: str) -> Tuple[int, ...]:
    if mode == "PW":
        iso = dt.isocalendar()
        return (iso[0], iso[1])
    if mode == "PM":
        return (dt.year, dt.month)
    return (dt.year, dt.month, dt.day)


def _is_market_hours_ist(now_dt: datetime) -> bool:
    if now_dt.weekday() >= 5:
        return False
    hm = (now_dt.hour, now_dt.minute)
    return (9, 15) <= hm <= (15, 30)


def format_ist_time(ts_ms: int, target_date_key: Optional[Tuple[int, int, int]], back_days: int, ref_date_key: Tuple[int, int, int]) -> str:
    """Format timestamp matching f_get_time_str in Q-Trend.txt."""
    if not ts_ms or ts_ms <= 0:
        return ""
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=IST)
    d_key = (dt.year, dt.month, dt.day)
    if target_date_key is not None and d_key != target_date_key:
        return ""
    is_today = (d_key == ref_date_key) or (back_days == 0)
    date_prefix = "" if is_today else f"{dt.day}/{dt.month} "
    return f"{date_prefix}{dt.hour}:{dt.minute:02d}"


def format_bo_time(ts_ms: int, ref_date_key: Tuple[int, int, int]) -> str:
    """Format BO timestamp matching f_get_bo_time_str (ignores back_days)."""
    if not ts_ms or ts_ms <= 0:
        return ""
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=IST)
    d_key = (dt.year, dt.month, dt.day)
    is_today = d_key == ref_date_key
    date_prefix = "" if is_today else f"{dt.day}/{dt.month} "
    return f"{date_prefix}{dt.hour}:{dt.minute:02d}"


def is_recent_timestamp(ts_ms: int, scan_tf: str, ref_ms: int) -> bool:
    """Match f_is_recent in Q-Trend.txt: 2m<=6m, 3m<=9m, 5m<=15m, 10m<=20m, 15m<=30m."""
    if not ts_ms or ts_ms <= 0:
        return False
    elapsed_min = (ref_ms - ts_ms) / 60000.0
    if elapsed_min < 0:
        return False
    win_map = {"2": 6.0, "3": 9.0, "5": 15.0, "10": 20.0, "15": 30.0}
    win = win_map.get(str(scan_tf))
    return (elapsed_min <= win) if win is not None else False


def format_obv_value(val: float, val50: float) -> str:
    v = 0.0 if (val is None or np.isnan(val)) else float(val)
    a = 0.0 if (val50 is None or np.isnan(val50)) else float(val50)
    abs_v = abs(v)
    prefix = "-" if v < 0 else ""
    if abs_v >= 1_000_000_000:
        s = f"{prefix}{abs_v / 1_000_000_000:.2f}B"
    elif abs_v >= 1_000_000:
        s = f"{prefix}{abs_v / 1_000_000:.2f}M"
    elif abs_v >= 1_000:
        s = f"{prefix}{abs_v / 1_000:.2f}K"
    else:
        s = f"{prefix}{abs_v:.2f}"
    return f"Bull ({s})" if v > a else f"Bear ({s})"


# =====================================================================
# PART 1: Q-TREND VALUE TABLE (Chart TF vs HTF)
# =====================================================================
def compute_value_table_metrics(
    df_chart: pd.DataFrame,
    df_htf: Optional[pd.DataFrame],
    df_bench_chart: Optional[pd.DataFrame],
    df_bench_htf: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    """Compute Part 1 Value Table metrics (ST, RSI, OBV, RS / NIFTY) for Chart & HTF."""
    def _calc_one(df_in: Optional[pd.DataFrame], df_b: Optional[pd.DataFrame]) -> Dict[str, Any]:
        df = _normalize_candles(df_in) if df_in is not None else pd.DataFrame()
        if df.empty:
            return {"ok": False}
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)
        v = df["volume"].to_numpy(dtype=float)

        _, st1_dir = compute_supertrend(h, l, c, ST_MULT_FAST, ST_LEN)
        _, st3_dir = compute_supertrend(h, l, c, ST_MULT_SLOW, ST_LEN)
        rsi = compute_rsi(c, RSI_LEN)
        obv, obv50, has_vol = compute_obv(c, v)

        b_close = _align_benchmark_close(df["timestamp"], df_b)
        rs = np.where((~np.isnan(b_close)) & (b_close != 0), c / b_close, 1.0)
        rs50 = compute_sma(rs, RS_SMA_LEN)

        t1 = 1 if st3_dir[-1] == -1 else -1
        t2 = 1 if st1_dir[-1] == -1 else -1
        st_state = 1 if (t1 == 1 and t2 == 1) else (-1 if (t1 == -1 and t2 == -1) else 0)
        last_rsi = 50.0 if np.isnan(rsi[-1]) else float(rsi[-1])
        last_obv = 0.0 if np.isnan(obv[-1]) else float(obv[-1])
        last_obv50 = 0.0 if np.isnan(obv50[-1]) else float(obv50[-1])
        last_rs = 1.0 if np.isnan(rs[-1]) else float(rs[-1])
        last_rs50 = 1.0 if np.isnan(rs50[-1]) else float(rs50[-1])

        return {
            "ok": True,
            "st_text": "Bull" if t1 == 1 else "Bear",
            "st_state": st_state,
            "rsi_val": round(last_rsi, 2),
            "rsi_text": f"Bull ({last_rsi:.2f})" if last_rsi > RSI_LEVEL else f"Bear ({last_rsi:.2f})",
            "rsi_bull": last_rsi > RSI_LEVEL,
            "obv_val": last_obv,
            "obv_bull": (last_obv > last_obv50) if has_vol else True,
            "obv_text": format_obv_value(last_obv, last_obv50) if has_vol else "N/A (No Vol)",
            "has_vol": has_vol,
            "rs_val": round(last_rs, 4),
            "rs_bull": last_rs > last_rs50,
            "rs_text": f"Bull ({last_rs:.4f})" if last_rs > last_rs50 else f"Bear ({last_rs:.4f})",
        }

    return {
        "chart": _calc_one(df_chart, df_bench_chart),
        "htf": _calc_one(df_htf, df_bench_htf),
    }


# =====================================================================
# PART 2: TREND & MOMENTUM SCANNER (Exact f_signal_data port)
# =====================================================================
def analyze_symbol_from_candles(
    symbol: str,
    df_candles: pd.DataFrame,
    df_bench: Optional[pd.DataFrame] = None,
    scan_tf: str = "5",
    bo_period: str = "PD",
    bo_candle_size: float = 0.25,
    cr_back_days: int = 0,
    st_cr_back_days: int = 0,
    live_ltp: Optional[float] = None,
    dx_both_st_cross: bool = False,
) -> Dict[str, Any]:
    """Run full Q-Trend Scanner v2.0 logic across an ordered OHLCV candle DataFrame."""
    df = _normalize_candles(df_candles)
    if df.empty:
        return {"Symbol": symbol, "HasData": False}

    n = len(df)
    ts_list = [t.to_pydatetime() for t in df["timestamp"]]
    o_arr = df["open"].to_numpy(dtype=float).copy()
    h_arr = df["high"].to_numpy(dtype=float).copy()
    l_arr = df["low"].to_numpy(dtype=float).copy()
    c_arr = df["close"].to_numpy(dtype=float).copy()
    v_arr = df["volume"].to_numpy(dtype=float).copy()

    now_ist = datetime.now(IST)
    now_ms = int(now_ist.timestamp() * 1000)
    is_live_session = bool(live_ltp is not None and live_ltp > 0 and _is_market_hours_ist(now_ist))

    # Apply live LTP to the current forming bar BEFORE computing ST/RSI/OBV/RS/BO
    # so every indicator stays synced with TradingView's live candle.
    # Guard date match so prior trading day's close is never overwritten on holidays
    # or before today's first candle arrives.
    if is_live_session and ts_list[-1].date() == now_ist.date():
        lp = float(live_ltp)
        c_arr[-1] = lp
        if lp > h_arr[-1]:
            h_arr[-1] = lp
        if lp < l_arr[-1]:
            l_arr[-1] = lp

    # Core indicators
    st1_val_arr, st1_dir = compute_supertrend(h_arr, l_arr, c_arr, ST_MULT_FAST, ST_LEN)
    st3_val_arr, st3_dir = compute_supertrend(h_arr, l_arr, c_arr, ST_MULT_SLOW, ST_LEN)
    rsi_arr = compute_rsi(c_arr, RSI_LEN)
    obv_arr, obv_sma_arr, has_vol = compute_obv(c_arr, v_arr)

    b_close = _align_benchmark_close(df["timestamp"], df_bench)
    has_bench = bool(np.any(~np.isnan(b_close) & (b_close != 0)))
    rs_arr = np.where((~np.isnan(b_close)) & (b_close != 0), c_arr / b_close, 1.0)
    rs_sma_arr = compute_sma(rs_arr, RS_SMA_LEN)

    # Rolling per-day history arrays (up to 29 trading days matching Q-Trend.txt)
    max_hist = 29
    day_keys: List[Tuple[int, int, int]] = []
    cross_times: List[int] = [0]
    st_cross_times: List[int] = [0]
    day_sig_state: List[int] = [0]
    day_close: List[float] = [0.0]
    day_r: List[float] = [50.0]
    day_obv: List[float] = [0.0]
    day_st: List[int] = [0]
    day_st_cr_dir: List[int] = [0]
    day_pct: List[float] = [0.0]
    day_bo_time: List[int] = [0]
    day_bo_dir: List[int] = [0]

    prev_day_close = np.nan
    last_day_key: Optional[Tuple[int, int, int]] = None

    # BO period state
    pd_h = np.nan
    pd_l = np.nan
    cur_h = np.nan
    cur_l = np.nan
    last_bo_key: Optional[Tuple[int, ...]] = None
    bo_time_ms = 0
    bo_dir = 0

    prev_sig = 0
    prev_st3_dir = int(st3_dir[0])
    prev_close = np.nan
    last_ts_ms = 0

    for i in range(n):
        dt = ts_list[i]
        ts_ms = int(dt.timestamp() * 1000)
        o, h, l, c = o_arr[i], h_arr[i], l_arr[i], c_arr[i]

        d_key = (dt.year, dt.month, dt.day)
        is_new_day = last_day_key is not None and d_key != last_day_key
        if last_day_key is None:
            day_keys.append(d_key)
        elif is_new_day:
            prev_day_close = prev_close
            day_keys.insert(0, d_key)
            cross_times.insert(0, 0)
            st_cross_times.insert(0, 0)
            day_sig_state.insert(0, 0)
            day_close.insert(0, 0.0)
            day_r.insert(0, 50.0)
            day_obv.insert(0, 0.0)
            day_st.insert(0, 0)
            day_st_cr_dir.insert(0, 0)
            day_pct.insert(0, 0.0)
            day_bo_time.insert(0, 0)
            day_bo_dir.insert(0, 0)
            if len(cross_times) > max_hist:
                day_keys.pop()
                cross_times.pop()
                st_cross_times.pop()
                day_sig_state.pop()
                day_close.pop()
                day_r.pop()
                day_obv.pop()
                day_st.pop()
                day_st_cr_dir.pop()
                day_pct.pop()
                day_bo_time.pop()
                day_bo_dir.pop()
        last_day_key = d_key

        # BO period tracking
        b_key = _period_key(dt, bo_period)
        is_new_bo = last_bo_key is not None and b_key != last_bo_key
        if is_new_bo:
            pd_h = cur_h
            pd_l = cur_l
            cur_h = h
            cur_l = l
            bo_time_ms = 0
            bo_dir = 0
        else:
            cur_h = h if np.isnan(cur_h) else max(cur_h, h)
            cur_l = l if np.isnan(cur_l) else min(cur_l, l)
        last_bo_key = b_key

        c_size_pct = (abs(c - o) / o) * 100.0 if o != 0 else 0.0
        if not np.isnan(prev_close) and not np.isnan(pd_h) and not np.isnan(pd_l):
            cross_up = c > pd_h and prev_close <= pd_h
            cross_dn = c < pd_l and prev_close >= pd_l
            if cross_up and c_size_pct >= bo_candle_size:
                bo_time_ms = ts_ms
                bo_dir = 1
            elif cross_dn and c_size_pct >= bo_candle_size:
                bo_time_ms = ts_ms
                bo_dir = -1

        # Quad Trend states
        d1 = int(st1_dir[i])
        d3 = int(st3_dir[i])
        st_state = 1 if (d1 == -1 and d3 == -1) else (-1 if (d1 == 1 and d3 == 1) else 0)

        # DX-Trend mode: ON = ST(10,1) crossing ST(10,3) line crossover; OFF = Price crossing ST(10,3) flip
        if dx_both_st_cross:
            s1_v = st1_val_arr[i]
            s3_v = st3_val_arr[i]
            if (
                i > 0
                and not np.isnan(s1_v)
                and not np.isnan(s3_v)
                and not np.isnan(st1_val_arr[i - 1])
                and not np.isnan(st3_val_arr[i - 1])
            ):
                p_s1 = st1_val_arr[i - 1]
                p_s3 = st3_val_arr[i - 1]
                if s1_v > s3_v and p_s1 <= p_s3:
                    st3_cross = True
                    st3_cross_dir = 1
                elif s1_v < s3_v and p_s1 >= p_s3:
                    st3_cross = True
                    st3_cross_dir = -1
                else:
                    st3_cross = False
                    st3_cross_dir = 0
            else:
                st3_cross = False
                st3_cross_dir = 0
        else:
            st3_cross = (i > 0) and (d3 != prev_st3_dir)
            st3_cross_dir = 1 if d3 == -1 else -1

        r_val = float(rsi_arr[i]) if not np.isnan(rsi_arr[i]) else np.nan
        obv_val = float(obv_arr[i])
        obv_s = float(obv_sma_arr[i]) if not np.isnan(obv_sma_arr[i]) else np.nan
        rs_val = float(rs_arr[i])
        rs_s = float(rs_sma_arr[i]) if not np.isnan(rs_sma_arr[i]) else np.nan

        bull_obv = (obv_val > obv_s) if (has_vol and not np.isnan(obv_s)) else (True if not has_vol else False)
        obv_flag = (1.0 if obv_val > obv_s else -1.0) if (has_vol and not np.isnan(obv_s)) else 0.0
        bull_rs = (rs_val > rs_s) if (has_bench and not np.isnan(rs_s)) else False
        bear_rs = (rs_val < rs_s) if (has_bench and not np.isnan(rs_s)) else False

        bull = (
            (d1 == -1)
            and (d3 == -1)
            and (not np.isnan(r_val) and r_val > RSI_LEVEL)
            and bull_obv
            and bull_rs
        )
        bear = (
            (d1 == 1)
            and (d3 == 1)
            and (not np.isnan(r_val) and r_val < RSI_LEVEL)
            and (not bull_obv)
            and bear_rs
        )
        sig = 1 if bull else (-1 if bear else 0)
        is_cross = (i > 0) and (sig != prev_sig) and (sig != 0)

        if is_cross:
            cross_times[0] = ts_ms
        if st3_cross:
            st_cross_times[0] = ts_ms
            day_st_cr_dir[0] = st3_cross_dir

        pct_chg = (
            (c - prev_day_close) / prev_day_close * 100.0
            if (not np.isnan(prev_day_close) and prev_day_close != 0)
            else 0.0
        )

        day_sig_state[0] = sig
        day_close[0] = c
        day_r[0] = 50.0 if np.isnan(r_val) else r_val
        day_obv[0] = obv_flag
        day_st[0] = st_state
        day_pct[0] = pct_chg
        day_bo_time[0] = bo_time_ms
        day_bo_dir[0] = bo_dir

        prev_sig = sig
        prev_st3_dir = d3
        prev_close = c
        last_ts_ms = ts_ms

    # Pick requested lookback indices (clamped safely)
    safe_bd = max(0, min(int(cr_back_days), len(cross_times) - 1))
    safe_st_bd = max(0, min(int(st_cr_back_days), len(st_cross_times) - 1))

    ret_tzero_ms = cross_times[safe_bd]
    ret_sig = day_sig_state[safe_bd]
    ret_st_cr_ms = st_cross_times[safe_st_bd]
    ret_st_cr_dir = day_st_cr_dir[safe_st_bd]
    ret_close = day_close[safe_bd]
    ret_rsi = day_r[safe_bd]
    ret_obv = day_obv[safe_bd]
    ret_st = day_st[safe_bd]
    ret_pct = day_pct[safe_bd]
    ret_bo_ms = day_bo_time[0]
    ret_bo_dir = day_bo_dir[0]

    # Live LTP overlay when viewing today (for cases outside market hours where LTP differs from stale candle)
    if safe_bd == 0 and live_ltp is not None and live_ltp > 0:
        ret_close = float(live_ltp)
        if not np.isnan(prev_day_close) and prev_day_close != 0:
            ret_pct = (ret_close - prev_day_close) / prev_day_close * 100.0

    ref_date_key = day_keys[0] if day_keys else (now_ist.year, now_ist.month, now_ist.day)
    tzero_date_key = day_keys[safe_bd] if safe_bd < len(day_keys) else ref_date_key
    dx_date_key = day_keys[safe_st_bd] if safe_st_bd < len(day_keys) else ref_date_key

    tzero_str = format_ist_time(ret_tzero_ms, tzero_date_key, safe_bd, ref_date_key) if ret_sig != 0 else ""
    dx_str = format_ist_time(ret_st_cr_ms, dx_date_key, safe_st_bd, ref_date_key) if ret_st_cr_dir != 0 else ""
    bo_str = format_bo_time(ret_bo_ms, ref_date_key) if ret_bo_dir != 0 else ""

    ref_ms = max(last_ts_ms, now_ms) if is_live_session else last_ts_ms
    tzero_recent = is_recent_timestamp(ret_tzero_ms, scan_tf, ref_ms) if tzero_str else False
    dx_recent = is_recent_timestamp(ret_st_cr_ms, scan_tf, ref_ms) if dx_str else False

    rs_last_bull = bool(
        has_bench
        and not np.isnan(rs_sma_arr[-1])
        and rs_arr[-1] > rs_sma_arr[-1]
    )
    vt_t1 = 1 if int(st3_dir[-1]) == -1 else -1
    vt_t2 = 1 if int(st1_dir[-1]) == -1 else -1
    vt_st_state = 1 if (vt_t1 == 1 and vt_t2 == 1) else (-1 if (vt_t1 == -1 and vt_t2 == -1) else 0)
    vt_last_rsi = 50.0 if np.isnan(rsi_arr[-1]) else float(rsi_arr[-1])
    vt_last_obv = 0.0 if np.isnan(obv_arr[-1]) else float(obv_arr[-1])
    vt_last_obv50 = 0.0 if np.isnan(obv_sma_arr[-1]) else float(obv_sma_arr[-1])
    vt_last_rs = 1.0 if np.isnan(rs_arr[-1]) else float(rs_arr[-1])
    st1_last = float(st1_val_arr[-1]) if not np.isnan(st1_val_arr[-1]) else np.nan
    st3_last = float(st3_val_arr[-1]) if not np.isnan(st3_val_arr[-1]) else np.nan
    st1_diff_pct = (
        round(((float(ret_close) - st1_last) / st1_last) * 100.0, 2)
        if (not np.isnan(st1_last) and st1_last != 0)
        else np.nan
    )
    st3_diff_pct = (
        round(((float(ret_close) - st3_last) / st3_last) * 100.0, 2)
        if (not np.isnan(st3_last) and st3_last != 0)
        else np.nan
    )

    return {
        "Symbol": symbol,
        "HasData": True,
        "has_candles": True,
        "LTP": round(float(ret_close), 2),
        "% CHG": round(float(ret_pct), 2),
        "RSI": round(float(ret_rsi), 2),
        "OBV": "Up" if ret_obv > 0 else ("Down" if has_vol else "N/A"),
        "obv_flag": float(ret_obv),
        "has_vol": has_vol,
        "st_state": int(ret_st),
        "st_fast_dir": int(st1_dir[-1]),
        "st_slow_dir": int(st3_dir[-1]),
        "st1_val": round(st1_last, 2) if not np.isnan(st1_last) else np.nan,
        "st3_val": round(st3_last, 2) if not np.isnan(st3_last) else np.nan,
        "st1_diff_pct": st1_diff_pct,
        "st3_diff_pct": st3_diff_pct,
        "rs_bull": rs_last_bull,
        "vt_st_text": "Bull" if vt_t1 == 1 else "Bear",
        "vt_st_state": vt_st_state,
        "vt_rsi_text": f"Bull ({vt_last_rsi:.2f})" if vt_last_rsi > RSI_LEVEL else f"Bear ({vt_last_rsi:.2f})",
        "vt_rsi_bull": bool(vt_last_rsi > RSI_LEVEL),
        "vt_obv_text": format_obv_value(vt_last_obv, vt_last_obv50) if has_vol else "N/A (No Vol)",
        "vt_obv_bull": bool(vt_last_obv > vt_last_obv50) if has_vol else True,
        "vt_rs_text": f"Bull ({vt_last_rs:.4f})" if rs_last_bull else f"Bear ({vt_last_rs:.4f})",
        "DX-Trend": dx_str,
        "dx_time_ms": int(ret_st_cr_ms) if dx_str else 0,
        "dx_dir": int(ret_st_cr_dir),
        "dx_recent": dx_recent,
        "T-Zero": tzero_str,
        "tzero_time_ms": int(ret_tzero_ms) if tzero_str else 0,
        "sig": int(ret_sig),
        "tzero_recent": tzero_recent,
        "BO": bo_str,
        "bo_time_ms": int(ret_bo_ms) if bo_str else 0,
        "bo_dir": int(ret_bo_dir),
        "BO High": round(float(pd_h), 2) if not np.isnan(pd_h) else np.nan,
        "BO Low": round(float(pd_l), 2) if not np.isnan(pd_l) else np.nan,
    }


def analyze_symbol_from_ohlc(
    symbol: str,
    ltp: float,
    prev_day_close: Optional[float] = None,
    bo_prev_h: Optional[float] = None,
    bo_prev_l: Optional[float] = None,
) -> Dict[str, Any]:
    """Lightweight Bhavcopy EOD fallback when no intraday/multi-day candle history exists."""
    price = float(ltp) if (ltp is not None and not pd.isna(ltp) and ltp > 0) else 0.0
    if price <= 0:
        return {"Symbol": symbol, "HasData": False}
    pdc = float(prev_day_close) if (prev_day_close is not None and not pd.isna(prev_day_close) and prev_day_close > 0) else price
    pct_chg = (price - pdc) / pdc * 100.0 if pdc != 0 else 0.0
    return {
        "Symbol": symbol,
        "HasData": True,
        "has_candles": False,
        "LTP": round(price, 2),
        "% CHG": round(pct_chg, 2),
        "RSI": np.nan,
        "OBV": "—",
        "obv_flag": 0.0,
        "has_vol": False,
        "st_state": 0,
        "st_fast_dir": 0,
        "st_slow_dir": 0,
        "st1_val": np.nan,
        "st3_val": np.nan,
        "st1_diff_pct": np.nan,
        "st3_diff_pct": np.nan,
        "rs_bull": False,
        "DX-Trend": "",
        "dx_time_ms": 0,
        "dx_dir": 0,
        "dx_recent": False,
        "T-Zero": "",
        "tzero_time_ms": 0,
        "sig": 0,
        "tzero_recent": False,
        "BO": "",
        "bo_time_ms": 0,
        "bo_dir": 0,
        "BO High": round(float(bo_prev_h), 2) if (bo_prev_h is not None and not pd.isna(bo_prev_h)) else np.nan,
        "BO Low": round(float(bo_prev_l), 2) if (bo_prev_l is not None and not pd.isna(bo_prev_l)) else np.nan,
    }


def sort_scanner_df(df: pd.DataFrame, sort_sel: str, st_diff_mult: str = "3") -> pd.DataFrame:
    """Sort scanner DataFrame matching all Q-Trend.txt sort modes plus Diff ST."""
    if df.empty:
        return df

    if sort_sel == "Alphabetical":
        return df.sort_values(by=["Symbol"], ascending=[True]).reset_index(drop=True)
    if sort_sel == "Price":
        return df.sort_values(by=["LTP", "Symbol"], ascending=[False, True]).reset_index(drop=True)
    if sort_sel == "Percentage":
        return df.sort_values(by=["% CHG", "Symbol"], ascending=[False, True]).reset_index(drop=True)
    if sort_sel == "RSI":
        return df.sort_values(by=["RSI", "Symbol"], ascending=[False, True], na_position="last").reset_index(drop=True)
    if sort_sel == "OBV":
        return df.sort_values(by=["obv_flag", "% CHG", "Symbol"], ascending=[False, False, True]).reset_index(drop=True)
    if sort_sel == "Diff ST":
        d_col = "st1_diff_pct" if str(st_diff_mult) == "1" else "st3_diff_pct"
        if d_col in df.columns:
            tmp = df.copy()
            tmp["_abs_st"] = tmp[d_col].abs()
            tmp = tmp.sort_values(by=["_abs_st", "Symbol"], ascending=[True, True], na_position="last")
            return tmp.drop(columns=["_abs_st"]).reset_index(drop=True)
    if sort_sel in ("T-Zero", "DX-Trend", "BO"):
        ms_col = {"T-Zero": "tzero_time_ms", "DX-Trend": "dx_time_ms", "BO": "bo_time_ms"}[sort_sel]
        tmp = df.copy()
        tmp["_has_ts"] = (tmp[ms_col] > 0).astype(int)
        tmp = tmp.sort_values(by=["_has_ts", ms_col, "Symbol"], ascending=[False, False, True])
        return tmp.drop(columns=["_has_ts"]).reset_index(drop=True)

    return df.sort_values(by=["% CHG", "Symbol"], ascending=[False, True]).reset_index(drop=True)


def build_hover_chart_data(
    df_in: Optional[pd.DataFrame],
    bench_ts_ns: Optional[np.ndarray],
    bench_close: Optional[np.ndarray],
    tf_label: str = "5",
    max_bars: int = 65,
    live_ltp: Optional[float] = None,
    now_ist: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    """Fast compact OHLCV + Dual ST + RSI(21) + OBV(50) + RS(50) payload for SVG hover charts."""
    if df_in is None or df_in.empty:
        return None

    c_full = df_in["close"].to_numpy(dtype=float)
    n_full = len(c_full)
    if n_full < 2:
        return None
    v_full = df_in["volume"].to_numpy(dtype=float) if "volume" in df_in.columns else np.zeros(n_full, dtype=float)
    ts_ser = df_in["timestamp"]

    if now_ist is None:
        now_ist = datetime.now(IST)
    last_dt = ts_ser.iloc[-1]
    last_date = last_dt.date() if hasattr(last_dt, "date") else None
    apply_live = (
        live_ltp is not None
        and live_ltp > 0
        and _is_market_hours_ist(now_ist)
        and last_date == now_ist.date()
    )
    if apply_live:
        c_full = c_full.copy()
        c_full[-1] = float(live_ltp)

    # Vectorized OBV on full history so raw OBV matches table & TradingView identically
    obv_full, obv_sma_full, has_vol = compute_obv(c_full, v_full)

    # Trim tail warmup window for fast ST(10), RSI(21), RS(50) computation (~5x-10x faster!)
    mb = int(max_bars)
    w_start = max(0, n_full - (mb + 160))
    o_arr = df_in["open"].to_numpy(dtype=float)[w_start:]
    h_arr = df_in["high"].to_numpy(dtype=float)[w_start:]
    l_arr = df_in["low"].to_numpy(dtype=float)[w_start:]
    c_arr = c_full[w_start:]
    if apply_live:
        lp = float(live_ltp)
        h_arr = h_arr.copy()
        l_arr = l_arr.copy()
        if lp > h_arr[-1]:
            h_arr[-1] = lp
        if lp < l_arr[-1]:
            l_arr[-1] = lp
    n = len(c_arr)

    # Share single ATR(10) pass across both ST(10,1) and ST(10,3)
    atr_w = compute_atr(h_arr, l_arr, c_arr, ST_LEN)
    hl2_w = (h_arr + l_arr) * 0.5
    st1_val, st1_dir = _compute_supertrend_from_atr(hl2_w, c_arr, atr_w, ST_MULT_FAST)
    st3_val, st3_dir = _compute_supertrend_from_atr(hl2_w, c_arr, atr_w, ST_MULT_SLOW)
    rsi_arr = compute_rsi(c_arr, RSI_LEN)

    ts_w = ts_ser.iloc[w_start:]
    if bench_ts_ns is not None and bench_close is not None and len(bench_ts_ns) > 0:
        s_ts_ns = _ts_to_epoch_ns(ts_w)
        idx = np.searchsorted(bench_ts_ns, s_ts_ns, side="right") - 1
        b_c = np.full(n, np.nan, dtype=float)
        valid = idx >= 0
        if np.any(valid):
            b_c[valid] = bench_close[idx[valid]]
        rs_arr = np.where((~np.isnan(b_c)) & (b_c != 0), c_arr / b_c, 1.0)
    else:
        rs_arr = np.ones(n, dtype=float)
    rs_sma_arr = compute_sma(rs_arr, RS_SMA_LEN)

    obv_arr = obv_full[w_start:]
    obv_sma_arr = obv_sma_full[w_start:]

    start = max(0, n - mb)
    ts_slice = ts_w.iloc[start:].tolist()
    prev_day = None
    if start > 0:
        p_dt = ts_w.iloc[start - 1]
        prev_day = (p_dt.year, p_dt.month, p_dt.day)

    o_l = o_arr.tolist()
    h_l = h_arr.tolist()
    l_l = l_arr.tolist()
    c_l = c_arr.tolist()
    s1_l = st1_val.tolist()
    d1_l = st1_dir.tolist()
    s3_l = st3_val.tolist()
    d3_l = st3_dir.tolist()
    rsi_l = rsi_arr.tolist()
    obv_l = obv_arr.tolist()
    os_l = obv_sma_arr.tolist()
    rs_l = rs_arr.tolist()
    rss_l = rs_sma_arr.tolist()
    isnan = math.isnan

    is_daily = str(tf_label) == "D"
    bars: List[list] = []
    for k, dt in enumerate(ts_slice):
        i = start + k
        yr, mo, dy = dt.year, dt.month, dt.day
        d_key = (yr, mo, dy)
        is_new_day = prev_day is not None and d_key != prev_day
        prev_day = d_key
        if is_daily:
            t_lbl = dt.strftime("%d %b")
            day_lbl = dt.strftime("%b") if (k > 0 and dy <= 7 and ts_slice[k - 1].month != mo) else ""
        else:
            t_lbl = f"{dt.hour:02d}:{dt.minute:02d}"
            day_lbl = str(dy) if is_new_day else ""

        s1v = s1_l[i]
        s3v = s3_l[i]
        rv = rsi_l[i]
        ov = obv_l[i]
        osv = os_l[i]
        rsv = rs_l[i]
        rssv = rss_l[i]
        bars.append([
            t_lbl,
            day_lbl,
            round(o_l[i], 2),
            round(h_l[i], 2),
            round(l_l[i], 2),
            round(c_l[i], 2),
            None if isnan(s1v) else round(s1v, 2),
            d1_l[i],
            None if isnan(s3v) else round(s3v, 2),
            d3_l[i],
            None if isnan(rv) else round(rv, 2),
            int(round(ov)) if (has_vol and not isnan(ov)) else None,
            int(round(osv)) if (has_vol and not isnan(osv)) else None,
            None if isnan(rsv) else round(rsv, 4),
            None if isnan(rssv) else round(rssv, 4),
        ])

    last_st1 = None if isnan(s1_l[-1]) else round(s1_l[-1], 2)
    last_st3 = None if isnan(s3_l[-1]) else round(s3_l[-1], 2)
    last_rsi = 50.0 if isnan(rsi_l[-1]) else rsi_l[-1]
    last_obv = 0.0 if isnan(obv_l[-1]) else obv_l[-1]
    last_obv50 = 0.0 if isnan(os_l[-1]) else os_l[-1]
    last_rs = 1.0 if isnan(rs_l[-1]) else rs_l[-1]
    last_rs50 = 1.0 if isnan(rss_l[-1]) else rss_l[-1]

    def _fmt_k(v: float) -> str:
        av = abs(v)
        pf = "-" if v < 0 else ""
        if av >= 1_000_000_000:
            return f"{pf}{av/1_000_000_000:.2f}B"
        if av >= 1_000_000:
            return f"{pf}{av/1_000_000:.2f}M"
        if av >= 1_000:
            return f"{pf}{av/1_000:.2f}K"
        return f"{pf}{av:.0f}"

    return {
        "tf": str(tf_label),
        "hv": bool(has_vol),
        "s1": last_st1,
        "d1": d1_l[-1],
        "s3": last_st3,
        "d3": d3_l[-1],
        "rsi": round(last_rsi, 2),
        "obv_t": _fmt_k(last_obv) if has_vol else "N/A",
        "obv50_t": _fmt_k(last_obv50) if has_vol else "—",
        "rs": round(last_rs, 4),
        "rs50": round(last_rs50, 4),
        "bars": bars,
    }


def build_workbench_chart_data(
    df_in: Optional[pd.DataFrame],
    bench_ts_ns: Optional[np.ndarray],
    bench_close: Optional[np.ndarray],
    tf_label: str = "5",
    max_bars: int = 320,
    live_ltp: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Build full interactive 4-pane TradingView Lightweight Charts payload for Q-Trend."""
    if df_in is None or df_in.empty:
        return None

    c_full = df_in["close"].to_numpy(dtype=float)
    n_full = len(c_full)
    if n_full < 2:
        return None
    o_full = df_in["open"].to_numpy(dtype=float)
    h_full = df_in["high"].to_numpy(dtype=float)
    l_full = df_in["low"].to_numpy(dtype=float)
    v_full = df_in["volume"].to_numpy(dtype=float) if "volume" in df_in.columns else np.zeros(n_full, dtype=float)
    ts_ser = df_in["timestamp"]

    now_ist = datetime.now(IST)
    last_dt = ts_ser.iloc[-1]
    last_date = last_dt.date() if hasattr(last_dt, "date") else None
    if (
        live_ltp is not None
        and live_ltp > 0
        and _is_market_hours_ist(now_ist)
        and last_date == now_ist.date()
    ):
        lp = float(live_ltp)
        c_full = c_full.copy()
        h_full = h_full.copy()
        l_full = l_full.copy()
        c_full[-1] = lp
        if lp > h_full[-1]:
            h_full[-1] = lp
        if lp < l_full[-1]:
            l_full[-1] = lp

    # Compute indicators over full history for exact TradingView alignment in workbench
    atr_f = compute_atr(h_full, l_full, c_full, ST_LEN)
    hl2_f = (h_full + l_full) * 0.5
    st1_val, st1_dir = _compute_supertrend_from_atr(hl2_f, c_full, atr_f, ST_MULT_FAST)
    st3_val, st3_dir = _compute_supertrend_from_atr(hl2_f, c_full, atr_f, ST_MULT_SLOW)
    rsi_arr = compute_rsi(c_full, RSI_LEN)
    obv_arr, obv_sma_arr, has_vol = compute_obv(c_full, v_full)

    ts_ns_full = _ts_to_epoch_ns(ts_ser)
    if bench_ts_ns is not None and bench_close is not None and len(bench_ts_ns) > 0:
        idx = np.searchsorted(bench_ts_ns, ts_ns_full, side="right") - 1
        b_c = np.full(n_full, np.nan, dtype=float)
        valid = idx >= 0
        if np.any(valid):
            b_c[valid] = bench_close[idx[valid]]
        rs_arr = np.where((~np.isnan(b_c)) & (b_c != 0), c_full / b_c, 1.0)
    else:
        rs_arr = np.ones(n_full, dtype=float)
    rs_sma_arr = compute_sma(rs_arr, RS_SMA_LEN)

    start = max(0, n_full - int(max_bars))
    # Shift UTC epoch seconds by +05:30 (19800s) so LWC displays exact IST axis labels
    times_ist = ((ts_ns_full[start:] // 1_000_000_000) + 19800).astype(int).tolist()
    ts_slice = ts_ser.iloc[start:].tolist()

    o_l = o_full[start:].tolist()
    h_l = h_full[start:].tolist()
    l_l = l_full[start:].tolist()
    c_l = c_full[start:].tolist()
    s1_l = st1_val[start:].tolist()
    d1_l = st1_dir[start:].tolist()
    s3_l = st3_val[start:].tolist()
    d3_l = st3_dir[start:].tolist()
    rsi_l = rsi_arr[start:].tolist()
    obv_l = obv_arr[start:].tolist()
    os_l = obv_sma_arr[start:].tolist()
    rs_l = rs_arr[start:].tolist()
    rss_l = rs_sma_arr[start:].tolist()
    isnan = math.isnan
    is_daily = str(tf_label).upper() == "D"

    bars: List[list] = []
    for i, dt in enumerate(ts_slice):
        t_lbl = dt.strftime("%d %b") if is_daily else f"{dt.strftime('%d %b')} {dt.hour:02d}:{dt.minute:02d}"
        s1v, s3v, rv = s1_l[i], s3_l[i], rsi_l[i]
        ov, osv = obv_l[i], os_l[i]
        rsv, rssv = rs_l[i], rss_l[i]
        bars.append([
            t_lbl,
            round(o_l[i], 2),
            round(h_l[i], 2),
            round(l_l[i], 2),
            round(c_l[i], 2),
            None if isnan(s1v) else round(s1v, 2),
            int(d1_l[i]),
            None if isnan(s3v) else round(s3v, 2),
            int(d3_l[i]),
            None if isnan(rv) else round(rv, 2),
            int(round(ov)) if (has_vol and not isnan(ov)) else None,
            int(round(osv)) if (has_vol and not isnan(osv)) else None,
            None if isnan(rsv) else round(rsv, 4),
            None if isnan(rssv) else round(rssv, 4),
        ])

    def _fmt_k(v: float) -> str:
        av = abs(v)
        pf = "-" if v < 0 else ""
        if av >= 1_000_000_000:
            return f"{pf}{av/1_000_000_000:.2f}B"
        if av >= 1_000_000:
            return f"{pf}{av/1_000_000:.2f}M"
        if av >= 1_000:
            return f"{pf}{av/1_000:.2f}K"
        return f"{pf}{av:.0f}"

    last_c = float(c_full[-1])
    # Day % change using previous trading day's close when intraday
    prev_c = float(c_full[-2])
    if not is_daily:
        d_last = ts_ser.iloc[-1].date()
        for j in range(n_full - 2, -1, -1):
            if ts_ser.iloc[j].date() != d_last:
                prev_c = float(c_full[j])
                break
    pct_chg = ((last_c - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0

    last_s1 = None if isnan(s1_l[-1]) else round(float(s1_l[-1]), 2)
    last_s3 = None if isnan(s3_l[-1]) else round(float(s3_l[-1]), 2)
    last_d1, last_d3 = int(d1_l[-1]), int(d3_l[-1])
    st_state = 1 if (last_d1 == -1 and last_d3 == -1) else (-1 if (last_d1 == 1 and last_d3 == 1) else 0)
    last_rsi = 50.0 if isnan(rsi_l[-1]) else float(rsi_l[-1])
    last_obv = 0.0 if isnan(obv_l[-1]) else float(obv_l[-1])
    last_obv50 = 0.0 if isnan(os_l[-1]) else float(os_l[-1])
    last_rs = 1.0 if isnan(rs_l[-1]) else float(rs_l[-1])
    last_rs50 = 1.0 if isnan(rss_l[-1]) else float(rss_l[-1])
    st1_diff = ((last_c - last_s1) / last_s1 * 100.0) if (last_s1 and last_s1 != 0) else None
    st3_diff = ((last_c - last_s3) / last_s3 * 100.0) if (last_s3 and last_s3 != 0) else None

    return {
        "tf": str(tf_label),
        "hv": bool(has_vol),
        "times": times_ist,
        "bars": bars,
        "last_c": round(last_c, 2),
        "prev_c": round(prev_c, 2),
        "pct_chg": round(pct_chg, 2),
        "s1": last_s1,
        "d1": last_d1,
        "s3": last_s3,
        "d3": last_d3,
        "st_state": st_state,
        "st1_diff_pct": round(st1_diff, 2) if st1_diff is not None else None,
        "st3_diff_pct": round(st3_diff, 2) if st3_diff is not None else None,
        "rsi": round(last_rsi, 2),
        "obv_t": _fmt_k(last_obv) if has_vol else "N/A",
        "obv50_t": _fmt_k(last_obv50) if has_vol else "—",
        "obv_bull": bool(has_vol and last_obv > last_obv50),
        "rs": round(last_rs, 4),
        "rs50": round(last_rs50, 4),
        "rs_bull": bool(last_rs > last_rs50),
    }
