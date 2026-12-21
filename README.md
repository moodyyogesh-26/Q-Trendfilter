# Q-Trend Filter v2.0

Streamlit multi-asset **Quad Trend (Q-Trend Scanner v2.0)** scanner combining the Definedge/Upstox API integration, daily `NSE.json` auto-updater, and NSE Bhavcopy fetcher/uploader architecture from **Camarilla Filter** with the full **Q-Trend.txt** Pine Script v6 logic.

## Features
- **Quad Trend Engine (`qtrend.py`)**
  - Dual Supertrend: Slow `(10, 3.0)` & Fast `(10, 1.0)` on `hl2` with exact Wilder ATR (`ta.rma`)
  - Momentum: `RSI(21)` vs `50` (with optional purple highlight between `rsi_min` & `rsi_max`)
  - Volume: `OBV` vs `SMA(OBV, 50)` (automatically falls back to `True` for indices with no volume, matching Pine `has_vol`)
  - Relative Strength: `Close / NIFTY` vs `SMA(RS, 50)` using live/historical `NSE:NIFTY` candles
  - **DX-Trend**: Slow Supertrend `(10, 3.0)` crossover timestamp & direction, with configurable `Back Days`
  - **T-Zero**: Exact timestamp when all 4 conditions align (`ST`, `RSI`, `OBV`, `RS`), with configurable `Back Days` & time-range filter
  - **BO (`PD` / `PW` / `PM`)**: Previous Day/Week/Month High/Low breakout timestamp filtered by minimum candle body `%`
  - Recent time yellow highlight (`<= 15m` on `5m`, `<= 30m` on `15m`)
  - **Part 1 Value Table**: Chart TF vs HTF (`ST`, `RSI`, `OBV`, `RS / NIFTY`) for any symbol in the current scan
- **Spot & Indices Tab**
  - All 15 stock groups (`High Alpha 1`, `High Alpha 2`, `Banks`, `IT`, `Auto`, `Healthcare`, `Finance`, `Realty`, `Metal`, `Energy`, `PSE`, `FMCG`, `Service`, `Infra`, `Consumer Durables`) + `All Groups` + `All Spot` (full F&O universe)
  - All 13 NSE sector indices (`show_idx_tb` toggle)
- **Options Tab**
  - Near / Next month ATM `CE` & `PE` options from NSE UDiFF F&O Bhavcopy + `NSE.json`
  - `Split`, `CE Max`, and `PE Max` layouts, `Min Strike`, `Max Lot`, and `TV` / `TP` / `Broker` scrip columns
  - Full Q-Trend calculation on option contract OHLCV candles against `NSE:NIFTY` benchmark

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- `data/token.json` is never copied from other projects — log in with **Definedge** (2-step OTP) or **Upstox** in the sidebar.
- Intraday candles with volume are required for exact `ST`, `RSI`, `OBV`, `RS`, `DX-Trend`, `T-Zero`, and `BO` timestamps. When offline, the scanner gracefully displays Bhavcopy EOD `LTP` and `% CHG`.
