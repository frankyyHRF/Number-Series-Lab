import gc
import io
import re
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests

# ==============================================================================
# PAGE & THEME SETUP
# ==============================================================================
st.set_page_config(page_title="HRF Stats & Number Series Lab", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background-color: #0d0d11; color: #ffffff; }
    [data-testid="stSidebar"] { background-color: #13131a; }
    h1, h2, h3, p, label, span { color: #ffffff !important; }
    div.stButton > button:first-child {
        background-color: #8a2be2;
        color: #ffffff;
        border-radius: 8px;
        font-weight: 700;
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📈 HRF STATS & NUMBER SERIES LAB")
st.caption("Standalone Bitcoin Return Distributions, Candle Streaks, 24h Clock Pivots & Price Magnets — Model By HRF")
st.divider()

# ==============================================================================
# SIDEBAR DATA & MEMORY CONTROLS
# ==============================================================================
data_url_input = st.sidebar.text_input(
    "🔗 Optional BTC Data Link (.parquet / .csv / Google Drive)",
    value="",
    help="Paste a direct or shared Google Drive link to a Parquet or CSV OHLCV file.",
)

if st.sidebar.button("🧹 Clear Cache & Free RAM"):
    st.cache_data.clear()
    gc.collect()
    st.rerun()

status_slot = st.sidebar.empty()


# ==============================================================================
# DATA LOADER (KRAKEN PUBLIC OHLC + PARQUET / CSV FULL HISTORY)
# ==============================================================================
def _extract_gdrive_id(url):
    m = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    m2 = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url)
    if m2:
        return m2.group(1)
    return None


def _open_remote_response(raw_url):
    u = raw_url.strip()
    file_id = _extract_gdrive_id(u)
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0"}

    if file_id:
        dl_url = f"https://drive.usercontent.google.com/download?export=download&id={file_id}&confirm=t"
        resp = session.get(dl_url, headers=headers, stream=True, timeout=180)
        resp.raise_for_status()
        ct = resp.headers.get("Content-Type", "")
        if "text/html" in ct:
            html_text = resp.text
            action_match = re.search(r'action="([^"]+)"', html_text)
            inputs = dict(re.findall(r'name="([^"]+)"\s+value="([^"]*)"', html_text))
            if action_match and inputs:
                action_url = action_match.group(1).replace("&amp;", "&")
                resp = session.get(action_url, params=inputs, headers=headers, stream=True, timeout=180)
                resp.raise_for_status()
                ct = resp.headers.get("Content-Type", "")
        if "text/html" in ct:
            raise ValueError("Google Drive returned HTML instead of data. Set link access to 'Anyone with the link'.")
        return resp

    resp = session.get(u, headers=headers, stream=True, timeout=180)
    resp.raise_for_status()
    return resp


def _normalize_ohlcv(df):
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]

    if not isinstance(out.index, pd.DatetimeIndex):
        time_col = next(
            (c for c in ["time", "timestamp", "date", "open_time", "datetime"] if c in out.columns),
            None,
        )
        if time_col is not None:
            ts = out[time_col]
            if pd.api.types.is_numeric_dtype(ts):
                s_vals = pd.to_numeric(ts, errors="coerce")
                max_v = float(s_vals.max()) if not s_vals.dropna().empty else 0.0
                unit = "us" if max_v > 1e14 else ("ms" if max_v > 1e11 else "s")
                idx = pd.to_datetime(s_vals, unit=unit, errors="coerce")
            else:
                idx = pd.to_datetime(ts, errors="coerce")
            out.index = idx
        else:
            out.index = pd.to_datetime(out.index, errors="coerce")
    else:
        out.index = pd.to_datetime(out.index, errors="coerce")

    out.index.name = "time"
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in out.columns:
            if col == "open" and "close" in out.columns:
                out[col] = out["close"]
            elif col in {"high", "low"} and "close" in out.columns:
                out[col] = out["close"]
            else:
                out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)

    out = out[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    out = out[~out.index.isna()].sort_index()
    return out[~out.index.duplicated(keep="last")]


def _resample_ohlcv(df, rule):
    return (
        df.resample(rule)
        .agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        .dropna(subset=["close"])
    )


@st.cache_data(ttl=1800, max_entries=2, show_spinner="Loading & resampling remote BTC file...")
def _load_remote_file(raw_url, tf_label):
    rule_map = {
        "1m": "1min",
        "5m": "5min",
        "15m": "15min",
        "1h": "1h",
        "4h": "4h",
        "1day": "1D",
        "1 week": "1W",
        "1month": "1ME",
        "quarterly": "QE",
        "annually": "YE",
    }
    rule = rule_map.get(tf_label)
    if not rule:
        return None

    resp = _open_remote_response(raw_url)
    raw_bytes = resp.content
    if not raw_bytes:
        raise ValueError("Remote file is empty.")

    is_parquet = (
        ".parquet" in raw_url.lower()
        or raw_bytes[:4] == b"PAR1"
        or raw_bytes[-4:] == b"PAR1"
    )

    if is_parquet:
        buf = io.BytesIO(raw_bytes)
        del raw_bytes
        gc.collect()

        raw_df = pd.read_parquet(buf, engine="pyarrow")
        del buf
        gc.collect()

        cleaned = _normalize_ohlcv(raw_df)
        del raw_df
        gc.collect()

        if cleaned.empty:
            return None

        resampled = _resample_ohlcv(cleaned, rule)
        del cleaned
        gc.collect()
        return resampled

    buf = io.BytesIO(raw_bytes)
    del raw_bytes
    gc.collect()

    reader = pd.read_csv(buf, chunksize=50000)
    chunks = []
    for part in reader:
        cleaned = _normalize_ohlcv(part)
        if not cleaned.empty:
            chunks.append(_resample_ohlcv(cleaned, rule))
            del cleaned

    del reader, buf
    gc.collect()

    if not chunks:
        return None

    merged = pd.concat(chunks).sort_index()
    final_df = merged.groupby(level=0).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).sort_index()
    del chunks, merged
    gc.collect()
    return final_df


@st.cache_data(ttl=120, max_entries=4, show_spinner=False)
def _fetch_kraken_ohlc(tf_label):
    tf_map = {
        "1m": 1,
        "5m": 5,
        "15m": 15,
        "1h": 60,
        "4h": 240,
        "1day": 1440,
        "1 week": 10080,
        "1month": 21600,
        "quarterly": 21600,
        "annually": 21600,
    }
    k_int = tf_map.get(tf_label, 1440)
    url = f"https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval={k_int}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    if payload.get("error"):
        raise ValueError(", ".join(payload["error"]))

    result = payload.get("result", {})
    candle_key = next((k for k in result if k != "last"), None)
    if not candle_key or not result[candle_key]:
        return None

    rows = result[candle_key]
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "vwap", "volume", "count"])
    df["time"] = pd.to_datetime(pd.to_numeric(df["ts"], errors="coerce"), unit="s")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    df = df.dropna(subset=["time", "close"]).set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    resample_map = {"1month": "1ME", "quarterly": "QE", "annually": "YE"}
    if tf_label in resample_map:
        df = _resample_ohlcv(df, resample_map[tf_label])

    return df[["open", "high", "low", "close", "volume"]]


def load_btc_data(tf_label, file_url):
    notes = []
    df_live = None
    try:
        df_live = _fetch_kraken_ohlc(tf_label)
        if df_live is not None and not df_live.empty:
            notes.append(f"Kraken ({len(df_live)} bars)")
    except Exception as exc:
        notes.append(f"Kraken note: {exc}")

    if file_url.strip():
        try:
            df_file = _load_remote_file(file_url.strip(), tf_label)
            if df_file is not None and not df_file.empty:
                notes.append(f"File ({len(df_file)} bars)")
                if df_live is None or df_live.empty:
                    status_slot.caption("📡 Data: " + " | ".join(notes))
                    return df_file
                older = df_file[df_file.index < df_live.index.min()]
                if not older.empty:
                    combined = pd.concat([older, df_live]).sort_index()
                    merged = combined[~combined.index.duplicated(keep="last")]
                    del older, combined
                    gc.collect()
                    status_slot.caption(f"📡 Data: File + Kraken ({len(merged)} total bars)")
                    return merged
        except Exception as exc:
            notes.append(f"File error: {exc}")

    if notes:
        status_slot.caption("📡 Data: " + " | ".join(notes))
    return df_live


# ==============================================================================
# ANALYTICAL ENGINES: STATS, STREAKS & FORWARD BIAS, CLOCK PIVOTS, SERIES & LEVELS
# ==============================================================================
def compute_return_stats(close_series, bins=45, round_step=0.1):
    s = pd.Series(close_series).dropna().astype(np.float64)
    pct_ret = (s.pct_change().dropna() * 100.0)
    if pct_ret.empty:
        return None

    arr = pct_ret.to_numpy(dtype=np.float64)
    mean_v = float(np.mean(arr))
    median_v = float(np.median(arr))
    std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    if std_v > 1e-12 and len(arr) > 2:
        z = (arr - mean_v) / std_v
        skew_v = float(np.mean(z ** 3))
        kurt_v = float(np.mean(z ** 4) - 3.0)
    else:
        skew_v = 0.0
        kurt_v = 0.0

    step = max(float(round_step), 1e-4)
    rounded = (np.round(arr / step) * step).round(4)
    mode_vc = pd.Series(rounded).value_counts()
    r_mode = float(mode_vc.index[0]) if not mode_vc.empty else median_v

    counts, edges = np.histogram(arr, bins=int(bins))
    best_idx = int(np.argmax(counts))
    h_mode = float(0.5 * (edges[best_idx] + edges[best_idx + 1]))

    return {
        "pct_ret": pct_ret,
        "count": int(len(arr)),
        "mean": mean_v,
        "median": median_v,
        "rounded_mode": r_mode,
        "hist_mode": h_mode,
        "std": std_v,
        "skew": skew_v,
        "kurtosis": kurt_v,
        "bull_pct": float(np.mean(arr > 0) * 100.0),
        "bear_pct": float(np.mean(arr < 0) * 100.0),
        "min_ret": float(np.min(arr)),
        "max_ret": float(np.max(arr)),
    }


def analyze_candle_streaks_and_forward_bias(df, target_streak_len=5, fwd_horizon=7):
    work = df.dropna(subset=["open", "close"]).copy()
    n = len(work)
    h_len = max(1, int(fwd_horizon))
    t_len = max(1, int(target_streak_len))

    if n < t_len + h_len + 2:
        return None

    opens = work["open"].to_numpy(dtype=np.float64)
    closes = work["close"].to_numpy(dtype=np.float64)

    # Candle direction: +1 bullish (close > open), -1 bearish (close < open), 0 doji/flat
    dirs = np.where(closes > opens, 1, np.where(closes < opens, -1, 0))

    # Build consecutive run-length segments
    runs = []
    start_i = 0
    for i in range(1, n):
        if dirs[i] != dirs[i - 1]:
            runs.append((dirs[start_i], start_i, i - 1, i - start_i))
            start_i = i
    runs.append((dirs[start_i], start_i, n - 1, n - start_i))

    bull_lengths = [r[3] for r in runs if r[0] == 1]
    bear_lengths = [r[3] for r in runs if r[0] == -1]

    # Summary table across streak lengths 1..max_check
    max_check = max(8, t_len)
    summary_rows = []
    for k in range(1, max_check + 1):
        bull_fwd_rets = []
        bull_next_red = 0
        bull_next_green = 0

        bear_fwd_rets = []
        bear_next_green = 0
        bear_next_red = 0

        for r_dir, _, end_idx, r_len in runs:
            after_idx = end_idx + 1
            fwd_end = end_idx + h_len
            if after_idx >= n or fwd_end >= n:
                continue
            fwd_pct = ((closes[fwd_end] - closes[end_idx]) / closes[end_idx]) * 100.0
            next_dir = dirs[after_idx]

            if r_dir == 1 and r_len >= k:
                bull_fwd_rets.append(fwd_pct)
                if next_dir == -1:
                    bull_next_red += 1
                elif next_dir == 1:
                    bull_next_green += 1

            elif r_dir == -1 and r_len >= k:
                bear_fwd_rets.append(fwd_pct)
                if next_dir == 1:
                    bear_next_green += 1
                elif next_dir == -1:
                    bear_next_red += 1

        b_tot = len(bull_fwd_rets)
        d_tot = len(bear_fwd_rets)

        summary_rows.append({
            "Streak Length (≥N)": k,
            "Bull Streaks (n)": b_tot,
            "Next Candle Red % (After Bull)": round((bull_next_red / b_tot) * 100.0, 1) if b_tot else 0.0,
            f"Avg +{h_len} Bars After Bull (%)": round(float(np.mean(bull_fwd_rets)), 3) if b_tot else 0.0,
            "Bear Streaks (n)": d_tot,
            "Next Candle Green % (After Bear)": round((bear_next_green / d_tot) * 100.0, 1) if d_tot else 0.0,
            f"Avg +{h_len} Bars After Bear (%)": round(float(np.mean(bear_fwd_rets)), 3) if d_tot else 0.0,
        })

    # Specific target streak length (t_len) exact & >= t_len forward bias
    def _exact_or_at_least(req_dir, exact=False):
        fwd_list = []
        up_count = 0
        dn_count = 0
        for r_dir, _, end_idx, r_len in runs:
            fwd_end = end_idx + h_len
            if r_dir != req_dir or fwd_end >= n:
                continue
            cond = (r_len == t_len) if exact else (r_len >= t_len)
            if cond:
                chg = ((closes[fwd_end] - closes[end_idx]) / closes[end_idx]) * 100.0
                fwd_list.append(chg)
                if chg > 0:
                    up_count += 1
                elif chg < 0:
                    dn_count += 1
        cnt = len(fwd_list)
        avg_c = float(np.mean(fwd_list)) if cnt else 0.0
        med_c = float(np.median(fwd_list)) if cnt else 0.0
        bias = "Bullish Forward Bias" if avg_c > 0.05 else ("Bearish Forward Bias" if avg_c < -0.05 else "Neutral / Mixed")
        return {
            "n": cnt,
            "avg_pct": avg_c,
            "med_pct": med_c,
            "up_rate": (up_count / cnt) * 100.0 if cnt else 0.0,
            "dn_rate": (dn_count / cnt) * 100.0 if cnt else 0.0,
            "bias": bias,
        }

    # Current active streak at the end of the dataset
    curr_dir = int(dirs[-1])
    curr_len = 1
    for i in range(n - 2, -1, -1):
        if dirs[i] == curr_dir and curr_dir != 0:
            curr_len += 1
        else:
            break

    curr_label = "Bullish (Green)" if curr_dir == 1 else ("Bearish (Red)" if curr_dir == -1 else "Flat/Doji")

    return {
        "max_bull_streak": int(max(bull_lengths)) if bull_lengths else 0,
        "avg_bull_streak": round(float(np.mean(bull_lengths)), 2) if bull_lengths else 0.0,
        "max_bear_streak": int(max(bear_lengths)) if bear_lengths else 0,
        "avg_bear_streak": round(float(np.mean(bear_lengths)), 2) if bear_lengths else 0.0,
        "curr_streak_text": f"{curr_len} {curr_label}",
        "bull_ge_bias": _exact_or_at_least(1, exact=False),
        "bear_ge_bias": _exact_or_at_least(-1, exact=False),
        "bull_exact_bias": _exact_or_at_least(1, exact=True),
        "bear_exact_bias": _exact_or_at_least(-1, exact=True),
        "table_df": pd.DataFrame(summary_rows),
    }


def analyze_clock_and_pivots(df, target_hour=21, pivot_win=5):
    work = df.dropna(subset=["high", "low", "close"]).copy()
    if work.empty or not isinstance(work.index, pd.DatetimeIndex):
        return None

    work["ret_pct"] = work["close"].pct_change() * 100.0
    work["hour"] = work.index.hour
    work["minute"] = work.index.minute
    work["dow"] = work.index.day_name()
    work["day_key"] = work.index.date

    daily_tops = []
    daily_bots = []
    for _, grp in work.groupby("day_key", sort=False):
        if grp.empty:
            continue
        imax = grp["high"].idxmax()
        imin = grp["low"].idxmin()
        daily_tops.append({"hour": imax.hour, "minute": imax.minute, "dow": imax.day_name()})
        daily_bots.append({"hour": imin.hour, "minute": imin.minute, "dow": imin.day_name()})

    df_dtop = pd.DataFrame(daily_tops) if daily_tops else pd.DataFrame(columns=["hour", "minute", "dow"])
    df_dbot = pd.DataFrame(daily_bots) if daily_bots else pd.DataFrame(columns=["hour", "minute", "dow"])

    w_s = max(2, int(pivot_win))
    w_m = max(4, int(pivot_win) * 2)
    w_l = max(8, int(pivot_win) * 4)

    highs = work["high"].to_numpy(dtype=np.float64)
    lows = work["low"].to_numpy(dtype=np.float64)
    n = len(work)

    def _pivots(win):
        ph, pl = [], []
        for i in range(win, n - win):
            sh = highs[i - win : i + win + 1]
            sl = lows[i - win : i + win + 1]
            if highs[i] == np.max(sh) and np.sum(sh == highs[i]) == 1:
                ph.append(i)
            if lows[i] == np.min(sl) and np.sum(sl == lows[i]) == 1:
                pl.append(i)
        return work.index[ph], work.index[pl]

    sh_i, sl_i = _pivots(w_s)
    mh_i, ml_i = _pivots(w_m)
    lh_i, ll_i = _pivots(w_l)

    hr_sub = work[work["hour"] == int(target_hour)].dropna(subset=["ret_pct"])
    hr_info = None
    if not hr_sub.empty:
        arr = hr_sub["ret_pct"].to_numpy(dtype=np.float64)
        mode_vc = pd.Series(np.round(arr, 2)).value_counts()
        d_top_n = int((df_dtop["hour"] == int(target_hour)).sum()) if not df_dtop.empty else 0
        d_bot_n = int((df_dbot["hour"] == int(target_hour)).sum()) if not df_dbot.empty else 0
        s_piv_n = int((sh_i.hour == int(target_hour)).sum() + (sl_i.hour == int(target_hour)).sum())

        if d_top_n > d_bot_n * 1.15:
            role = "Top Maker Lean"
        elif d_bot_n > d_top_n * 1.15:
            role = "Bottom Maker Lean"
        else:
            role = "Pivot / Balanced"

        hr_info = {
            "hour": int(target_hour),
            "n_bars": int(len(arr)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "mode": float(mode_vc.index[0]) if not mode_vc.empty else float(np.median(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "bull_pct": float(np.mean(arr > 0) * 100.0),
            "bear_pct": float(np.mean(arr < 0) * 100.0),
            "daily_tops": d_top_n,
            "daily_bots": d_bot_n,
            "short_pivots": s_piv_n,
            "role": role,
        }

    def _fmt_top(idx_obj, attr, k=3):
        if len(idx_obj) == 0:
            return "N/A"
        vc = pd.Series(getattr(idx_obj, attr)).value_counts().head(k)
        return ", ".join([f"{idx_k} ({cnt_v})" for idx_k, cnt_v in vc.items()])

    rows = [
        {
            "Window": f"Short-Term (±{w_s} bars)",
            "Top Hours": _fmt_top(sh_i, "hour"),
            "Bottom Hours": _fmt_top(sl_i, "hour"),
            "Top Minutes": _fmt_top(sh_i, "minute"),
            "Bottom Minutes": _fmt_top(sl_i, "minute"),
            "Top Days": _fmt_top(sh_i, "day_name", 2),
        },
        {
            "Window": f"Mid-Term (±{w_m} bars)",
            "Top Hours": _fmt_top(mh_i, "hour"),
            "Bottom Hours": _fmt_top(ml_i, "hour"),
            "Top Minutes": _fmt_top(mh_i, "minute"),
            "Bottom Minutes": _fmt_top(ml_i, "minute"),
            "Top Days": _fmt_top(mh_i, "day_name", 2),
        },
        {
            "Window": f"Long-Term (±{w_l} bars)",
            "Top Hours": _fmt_top(lh_i, "hour"),
            "Bottom Hours": _fmt_top(ll_i, "hour"),
            "Top Minutes": _fmt_top(lh_i, "minute"),
            "Bottom Minutes": _fmt_top(ll_i, "minute"),
            "Top Days": _fmt_top(lh_i, "day_name", 2),
        },
        {
            "Window": "Daily High / Low",
            "Top Hours": ", ".join([f"{k} ({v})" for k, v in df_dtop["hour"].value_counts().head(3).items()]) if not df_dtop.empty else "N/A",
            "Bottom Hours": ", ".join([f"{k} ({v})" for k, v in df_dbot["hour"].value_counts().head(3).items()]) if not df_dbot.empty else "N/A",
            "Top Minutes": ", ".join([f"{k} ({v})" for k, v in df_dtop["minute"].value_counts().head(3).items()]) if not df_dtop.empty else "N/A",
            "Bottom Minutes": ", ".join([f"{k} ({v})" for k, v in df_dbot["minute"].value_counts().head(3).items()]) if not df_dbot.empty else "N/A",
            "Top Days": ", ".join([f"{k} ({v})" for k, v in df_dtop["dow"].value_counts().head(2).items()]) if not df_dtop.empty else "N/A",
        },
    ]

    return {"hr_info": hr_info, "rank_df": pd.DataFrame(rows)}


def _fib_up_to(max_n):
    seq = [1, 1]
    while seq[-1] + seq[-2] <= max_n:
        seq.append(seq[-1] + seq[-2])
    return seq


def _lucas_up_to(max_n):
    seq = [2, 1]
    while seq[-1] + seq[-2] <= max_n:
        seq.append(seq[-1] + seq[-2])
    return seq


def evaluate_number_series(close_series, model_name="Fibonacci"):
    arr = np.asarray(close_series, dtype=np.float64)
    n = len(arr)
    if n < 10:
        return pd.DataFrame()

    limit = min(144, n // 2)
    if model_name == "Fibonacci":
        lags = [x for x in _fib_up_to(limit) if 1 <= x < n]
    elif model_name == "Lucas":
        lags = [x for x in _lucas_up_to(limit) if 1 <= x < n]
    else:
        lags = [x for x in range(2, limit + 1) if all(x % d != 0 for d in range(2, int(x ** 0.5) + 1))]

    out_rows = []
    for lag in lags:
        chg = ((arr[lag:] - arr[:-lag]) / np.where(arr[:-lag] == 0, np.nan, arr[:-lag])) * 100.0
        chg = chg[~np.isnan(chg)]
        if len(chg) == 0:
            continue
        out_rows.append({
            "Lag Step": f"+{lag} bars ({model_name})",
            "Samples (n)": int(len(chg)),
            "Positive %": round(float(np.mean(chg > 0) * 100.0), 2),
            "Mean Shift (%)": round(float(np.mean(chg)), 3),
            "Median Shift (%)": round(float(np.median(chg)), 3),
            "Std Dev (%)": round(float(np.std(chg, ddof=1)), 3) if len(chg) > 1 else 0.0,
        })
    return pd.DataFrame(out_rows)


def analyze_price_level_magnet(df, price_level, tol_pct=0.5, pivot_win=3):
    work = df.dropna(subset=["high", "low", "close"]).copy()
    if work.empty or price_level <= 0:
        return None

    lvl = float(price_level)
    half_band = lvl * (float(tol_pct) / 100.0)
    low_b = lvl - half_band
    high_b = lvl + half_band

    highs = work["high"].to_numpy(dtype=np.float64)
    lows = work["low"].to_numpy(dtype=np.float64)
    closes = work["close"].to_numpy(dtype=np.float64)
    n = len(work)

    tagged = (highs >= low_b) & (lows <= high_b)
    closed_in_band = (closes >= low_b) & (closes <= high_b)

    crossings = int(np.sum((closes[:-1] > lvl) != (closes[1:] > lvl))) if n > 1 else 0

    pw = max(1, int(pivot_win))
    piv_mask = np.zeros(n, dtype=bool)
    for i in range(pw, n - pw):
        if highs[i] == np.max(highs[i - pw : i + pw + 1]) or lows[i] == np.min(lows[i - pw : i + pw + 1]):
            piv_mask[i] = True

    piv_tags = int(np.sum(tagged & piv_mask))

    sup_bounces = 0
    res_rejects = 0
    for i in range(n - 1):
        if not tagged[i]:
            continue
        if lows[i] <= lvl and closes[i + 1] > closes[i]:
            sup_bounces += 1
        if highs[i] >= lvl and closes[i + 1] < closes[i]:
            res_rejects += 1

    tag_n = int(np.sum(tagged))
    close_n = int(np.sum(closed_in_band))
    magnet_pct = (tag_n / n) * 100.0 if n > 0 else 0.0

    # Top recurring magnet levels from historical closes & pivots
    pool = np.concatenate([closes, highs[piv_mask], lows[piv_mask]])
    pool = pool[pool > 0]
    magnet_table = []
    if pool.size > 0:
        step = max(float(np.median(pool)) * (float(tol_pct) / 100.0) * 2.0, 1.0)
        vc = pd.Series(np.round(pool / step) * step).value_counts().head(8)
        for p_val, _ in vc.items():
            pf = float(p_val)
            hb = pf * (float(tol_pct) / 100.0)
            t_c = int(np.sum((highs >= pf - hb) & (lows <= pf + hb)))
            c_c = int(np.sum((closes >= pf - hb) & (closes <= pf + hb)))
            magnet_table.append({
                "Magnet Level ($)": round(pf, 2),
                "Band (±%)": f"±{tol_pct:.2f}%",
                "Tags": t_c,
                "Closes in Band": c_c,
                "Tag Rate (%)": round((t_c / n) * 100.0, 2),
            })

    return {
        "lvl": lvl,
        "low_b": low_b,
        "high_b": high_b,
        "n": n,
        "tag_n": tag_n,
        "close_n": close_n,
        "crossings": crossings,
        "piv_tags": piv_tags,
        "sup_bounces": sup_bounces,
        "res_rejects": res_rejects,
        "magnet_pct": magnet_pct,
        "tagged": tagged,
        "magnet_df": pd.DataFrame(magnet_table),
    }


# ==============================================================================
# MAIN WORKSPACE CONTROLS
# ==============================================================================
tf_choice = st.selectbox(
    "Select Timeframe / Period",
    ["1m", "5m", "15m", "1h", "4h", "1day", "1 week", "1month", "quarterly", "annually"],
    index=3,
)

c_ctrl1, c_ctrl2, c_ctrl3 = st.columns(3)
with c_ctrl1:
    clock_hour_input = st.number_input("24h Clock Hour (0–23)", min_value=0, max_value=23, value=21, step=1)
with c_ctrl2:
    streak_len_input = st.number_input("Streak Length (N Candles)", min_value=1, max_value=25, value=5, step=1)
with c_ctrl3:
    fwd_bars_input = st.number_input("Forward Bias Horizon (+Bars)", min_value=1, max_value=60, value=7, step=1)

c_lvl1, c_lvl2, c_lvl3 = st.columns(3)
with c_lvl1:
    price_lvl_input = st.number_input("Target BTC Price Level ($)", min_value=0.01, max_value=5000000.0, value=60000.0, step=100.0)
with c_lvl2:
    tol_pct_input = st.number_input("Level Band Tolerance (±%)", min_value=0.01, max_value=10.0, value=0.50, step=0.05)
with c_lvl3:
    pivot_win_input = st.number_input("Pivot Window (Bars)", min_value=2, max_value=50, value=5, step=1)

df_btc = load_btc_data(tf_choice, data_url_input)
if df_btc is None or df_btc.empty:
    st.error("❌ Could not load Bitcoin OHLCV data. Check your connection or data link.")
    st.stop()

close_btc = df_btc["close"].dropna()

# ------------------------------------------------------------------------------
# 1. HISTORICAL RETURNS & HISTOGRAM
# ------------------------------------------------------------------------------
st.subheader(f"1. Historical Return Stats & Histogram ({tf_choice})")
h_col1, h_col2 = st.columns(2)
with h_col1:
    bins_val = st.slider("Histogram Bins", min_value=15, max_value=120, value=45, step=5)
with h_col2:
    round_step_val = st.number_input("Mode Rounding Step (%)", min_value=0.01, max_value=10.0, value=0.10, step=0.05)

stats = compute_return_stats(close_btc, bins=bins_val, round_step=round_step_val)
if stats is not None:
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Mean Return", f"{stats['mean']:+.4f}%")
    r2.metric("Median Return", f"{stats['median']:+.4f}%")
    r3.metric("Mode (Rounded / Bin)", f"{stats['rounded_mode']:+.2f}% / {stats['hist_mode']:+.2f}%")
    r4.metric("Std Dev (Volatility)", f"{stats['std']:.4f}%")

    r5, r6, r7, r8 = st.columns(4)
    r5.metric("Bullish Bars", f"{stats['bull_pct']:.1f}%")
    r6.metric("Bearish Bars", f"{stats['bear_pct']:.1f}%")
    r7.metric("Skewness", f"{stats['skew']:+.3f}")
    r8.metric("Excess Kurtosis", f"{stats['kurtosis']:+.3f}")

    plt.style.use("dark_background")
    fig_h, ax_h = plt.subplots(figsize=(13, 4.2))
    ax_h.hist(stats["pct_ret"].to_numpy(), bins=int(bins_val), color="#8a2be2", alpha=0.78, edgecolor="#1c1c24")
    ax_h.axvline(stats["mean"], color="#00ffcc", linestyle="--", linewidth=2.0, label=f"Mean ({stats['mean']:+.3f}%)")
    ax_h.axvline(stats["median"], color="#ffd700", linestyle="-", linewidth=2.0, label=f"Median ({stats['median']:+.3f}%)")
    ax_h.axvline(stats["hist_mode"], color="#ff00ff", linestyle=":", linewidth=2.0, label=f"Modal Bin ({stats['hist_mode']:+.3f}%)")
    ax_h.set_title(f"BTC Historical Return Distribution ({tf_choice}, n={stats['count']})", fontweight="bold")
    ax_h.set_xlabel("Return (%)")
    ax_h.set_ylabel("Bars")
    ax_h.grid(True, color="#222222", alpha=0.5)
    ax_h.legend(loc="upper right", facecolor="#111111", edgecolor="#333333")
    plt.tight_layout()
    st.pyplot(fig_h)
    plt.close(fig_h)

st.divider()

# ------------------------------------------------------------------------------
# 2. BULLISH & BEARISH CANDLE STREAKS + FORWARD BIAS
# ------------------------------------------------------------------------------
st.subheader(f"2. Bullish & Bearish Candle Streaks + Forward Bias ({tf_choice}, +{int(fwd_bars_input)} Bars)")
streak_res = analyze_candle_streaks_and_forward_bias(
    df_btc,
    target_streak_len=int(streak_len_input),
    fwd_horizon=int(fwd_bars_input),
)

if streak_res is not None:
    st1, st2, st3, st4 = st.columns(4)
    st1.metric("Active Streak", streak_res["curr_streak_text"])
    st2.metric("Max / Avg Bull Streak", f"{streak_res['max_bull_streak']} / {streak_res['avg_bull_streak']} bars")
    st3.metric("Max / Avg Bear Streak", f"{streak_res['max_bear_streak']} / {streak_res['avg_bear_streak']} bars")
    st4.metric(f"After ≥{int(streak_len_input)} Bull Bars (+{int(fwd_bars_input)}b)", f"{streak_res['bull_ge_bias']['avg_pct']:+.3f}% ({streak_res['bull_ge_bias']['bias']})")

    f1, f2, f3, f4 = st.columns(4)
    f1.metric(f"After ≥{int(streak_len_input)} Bear Bars (+{int(fwd_bars_input)}b)", f"{streak_res['bear_ge_bias']['avg_pct']:+.3f}% ({streak_res['bear_ge_bias']['bias']})")
    f2.metric(f"Exact {int(streak_len_input)} Bull → +{int(fwd_bars_input)}b Avg", f"{streak_res['bull_exact_bias']['avg_pct']:+.3f}% (n={streak_res['bull_exact_bias']['n']})")
    f3.metric(f"Exact {int(streak_len_input)} Bear → +{int(fwd_bars_input)}b Avg", f"{streak_res['bear_exact_bias']['avg_pct']:+.3f}% (n={streak_res['bear_exact_bias']['n']})")
    f4.metric("Up / Down Rate (≥N Bull)", f"{streak_res['bull_ge_bias']['up_rate']:.1f}% / {streak_res['bull_ge_bias']['dn_rate']:.1f}%")

    st.dataframe(streak_res["table_df"], use_container_width=True)
else:
    st.info("Not enough bars for the selected streak length and forward horizon.")

st.divider()

# ------------------------------------------------------------------------------
# 3. 24-HOUR CLOCK INSPECTOR & TOP / BOTTOM / PIVOT RANKINGS
# ------------------------------------------------------------------------------
st.subheader(f"3. 24-Hour Clock (Hour {int(clock_hour_input):02d}) & Top / Bottom / Pivot Rankings")
clock_res = analyze_clock_and_pivots(df_btc, target_hour=int(clock_hour_input), pivot_win=int(pivot_win_input))

if clock_res is not None and clock_res["hr_info"] is not None:
    hi = clock_res["hr_info"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Hour {hi['hour']:02d} Mean / Median", f"{hi['mean']:+.3f}% / {hi['median']:+.3f}%")
    c2.metric(f"Hour {hi['hour']:02d} Mode / Std Dev", f"{hi['mode']:+.2f}% / {hi['std']:.3f}%")
    c3.metric(f"Hour {hi['hour']:02d} Bull / Bear", f"{hi['bull_pct']:.1f}% / {hi['bear_pct']:.1f}%")
    c4.metric(f"Hour {hi['hour']:02d} Role Lean", hi["role"])

    st.caption(
        f"Hour {hi['hour']:02d} across {hi['n_bars']} bars: Daily Tops = **{hi['daily_tops']}**, "
        f"Daily Bottoms = **{hi['daily_bots']}**, Short-Term Pivots = **{hi['short_pivots']}**."
    )
    st.dataframe(clock_res["rank_df"], use_container_width=True)
else:
    st.info("Datetime index is required for hour, minute, and day-of-week pivot rankings.")

st.divider()

# ------------------------------------------------------------------------------
# 4. NUMBER SERIES MODELS (FIBONACCI, LUCAS, PRIME LAGS)
# ------------------------------------------------------------------------------
st.subheader("4. Number Series Lag Analysis")
series_model = st.selectbox("Select Number Series", ["Fibonacci", "Lucas", "Prime Lags"], index=0)
series_df = evaluate_number_series(close_btc.to_numpy(dtype=np.float64), model_name=series_model)
if not series_df.empty:
    st.dataframe(series_df, use_container_width=True)
else:
    st.info("Need more bars to evaluate number-series lag shifts.")

st.divider()

# ------------------------------------------------------------------------------
# 5. SPECIFIC PRICE LEVEL & HISTORICAL MAGNET / S/R TRACKER
# ------------------------------------------------------------------------------
st.subheader(f"5. BTC Price Level & Magnet Tracker: ${price_lvl_input:,.2f} (±{tol_pct_input:.2f}%)")
lvl_res = analyze_price_level_magnet(
    df_btc,
    price_level=float(price_lvl_input),
    tol_pct=float(tol_pct_input),
    pivot_win=int(pivot_win_input),
)

if lvl_res is not None:
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Total Tags", f"{lvl_res['tag_n']} ({lvl_res['magnet_pct']:.2f}%)")
    p2.metric("Candle Closes in Band", f"{lvl_res['close_n']}")
    p3.metric("Level Crossings", f"{lvl_res['crossings']}")
    p4.metric("Swing Pivot Tags", f"{lvl_res['piv_tags']}")

    b1, b2, b3 = st.columns(3)
    b1.metric("Support Bounces", f"{lvl_res['sup_bounces']}")
    b2.metric("Resistance Rejections", f"{lvl_res['res_rejects']}")
    b3.metric("Price Band ($)", f"${lvl_res['low_b']:,.2f} – ${lvl_res['high_b']:,.2f}")

    fig_p, ax_p = plt.subplots(figsize=(13, 4.2))
    c_arr = close_btc.to_numpy(dtype=np.float64)
    ax_p.plot(close_btc.index, c_arr, color="#00ffcc", linewidth=1.5, label="BTC Close")
    ax_p.axhspan(lvl_res["low_b"], lvl_res["high_b"], color="#ff00ff", alpha=0.18, label=f"Zone ${lvl_res['lvl']:,.2f} (±{tol_pct_input:.2f}%)")
    ax_p.axhline(lvl_res["lvl"], color="#ff00ff", linestyle="--", linewidth=1.3)
    if np.any(lvl_res["tagged"]):
        ax_p.scatter(close_btc.index[lvl_res["tagged"]], c_arr[lvl_res["tagged"]], color="#ffd700", s=16, zorder=5, label="Tagged Bars")
    ax_p.set_title(f"BTC Price & ${lvl_res['lvl']:,.2f} Magnet Zone ({tf_choice})", fontweight="bold")
    ax_p.set_ylabel("Price ($)")
    ax_p.grid(True, color="#222222", alpha=0.5)
    ax_p.legend(loc="upper left", facecolor="#111111", edgecolor="#333333")
    plt.tight_layout()
    st.pyplot(fig_p)
    plt.close(fig_p)

    if not lvl_res["magnet_df"].empty:
        st.markdown("**Top Recurring Price Magnets in Loaded BTC History**")
        st.dataframe(lvl_res["magnet_df"], use_container_width=True)

gc.collect()
