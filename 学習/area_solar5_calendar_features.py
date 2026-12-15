#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""9エリア太陽光発電集中5地点気象データ ＆ カレンダー2変数ペア特徴量 ＆ ゼロ価格履歴特徴量モジュール。

機能:
1. 各エリアで太陽光発電(メガソーラー・分散PV)が集中する5地点の気象データ (日射量・直達日射・雲量・気温) を
   Open-Meteo の複数座標バッチAPI (1エリア1リクエスト) で取得し、30分粒度の Parquet マスター
   `database/天気9エリア/solar5_weather_9area_30min.parquet` を維持する。
   - `--backfill` : 2024-03-25 〜 当日+8日 までの全履歴＋予報を一括構築
   - `--update`   : 直近10日 〜 当日+8日 までを高速差分更新 (日次パイプライン用・約5秒)
2. カレンダー特徴量の2変数ペア組み合わせ (時刻コマ×祝日/休日、時刻コマ×曜日、時刻コマ×月、曜日×祝日、月×休日、前日休日×当日休日) を生成。
3. 厳密リークゼロ (確定済み <= D-1 のみ参照) のゼロ価格 (0.01円/kWh) 直近発生頻度・前日最安値特徴量を生成。
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import jpholiday
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(r"P:\エリアプライス2")
SOLAR5_PARQUET = ROOT / "database" / "天気9エリア" / "solar5_weather_9area_30min.parquet"
JEPX_MASTER = ROOT / "database" / "JPEXデータ" / "data" / "jepx_spot_summary_master.csv"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = ["shortwave_radiation", "direct_radiation", "cloud_cover", "temperature_2m"]

# 各エリアの太陽光発電導入集中5地点: (地点名, 緯度, 経度, エリア内太陽光設備重み)
SOLAR5_STATIONS: dict[str, list[tuple[str, float, float, float]]] = {
    "hokkaido": [
        ("tomakomai", 42.634, 141.605, 0.30),
        ("obihiro",   42.924, 143.196, 0.25),
        ("kushiro",   42.985, 144.382, 0.20),
        ("hakodate",  41.769, 140.729, 0.15),
        ("asahikawa", 43.771, 142.365, 0.10),
    ],
    "tohoku": [
        ("iwaki",     37.050, 140.888, 0.28),
        ("sendai",    38.268, 140.869, 0.24),
        ("koriyama",  37.400, 140.360, 0.18),
        ("hachinohe", 40.512, 141.488, 0.16),
        ("kitakami",  39.350, 141.115, 0.14),
    ],
    "tokyo": [
        ("mito",      36.342, 140.447, 0.26),
        ("narita",    35.776, 140.318, 0.24),
        ("utsunomiya",36.566, 139.883, 0.18),
        ("maebashi",  36.391, 139.060, 0.17),
        ("kumagaya",  36.147, 139.389, 0.15),
    ],
    "chubu": [
        ("hamamatsu", 34.711, 137.726, 0.25),
        ("tsu",       34.730, 136.509, 0.23),
        ("toyohashi", 34.769, 137.391, 0.20),
        ("gifu",      35.423, 136.761, 0.17),
        ("matsumoto", 36.238, 137.972, 0.15),
    ],
    "hokuriku": [
        ("toyama",    36.695, 137.211, 0.28),
        ("kanazawa",  36.561, 136.656, 0.26),
        ("fukui",     36.065, 136.222, 0.22),
        ("nanao",     37.043, 136.967, 0.12),
        ("tsuruga",   35.645, 136.055, 0.12),
    ],
    "kansai": [
        ("himeji",    34.815, 134.685, 0.30),
        ("wakayama",  34.226, 135.168, 0.22),
        ("hikone",    35.274, 136.259, 0.18),
        ("kashihara", 34.512, 135.793, 0.16),
        ("fukuchiyama",35.296,135.126, 0.14),
    ],
    "chugoku": [
        ("okayama",   34.662, 133.935, 0.30),
        ("fukuyama",  34.486, 133.362, 0.24),
        ("hofu",      34.053, 131.569, 0.22),
        ("yonago",    35.428, 133.331, 0.12),
        ("izumo",     35.367, 132.755, 0.12),
    ],
    "shikoku": [
        ("takamatsu", 34.340, 134.043, 0.27),
        ("matsuyama", 33.842, 132.765, 0.23),
        ("tokushima", 34.066, 134.559, 0.20),
        ("saijo",     33.919, 133.181, 0.15),
        ("kochi",     33.560, 133.531, 0.15),
    ],
    "kyushu": [
        ("kagoshima", 31.560, 130.558, 0.24),
        ("miyazaki",  31.911, 131.424, 0.22),
        ("kumamoto",  32.790, 130.742, 0.20),
        ("oita",      33.238, 131.613, 0.17),
        ("iizuka",    33.646, 130.691, 0.17),
    ],
}

AREA_JP = {
    "hokkaido": "北海道", "tohoku": "東北", "tokyo": "東京",
    "chubu": "中部", "hokuriku": "北陸", "kansai": "関西",
    "chugoku": "中国", "shikoku": "四国", "kyushu": "九州",
}

SOLAR5_FEATURE_COLS = [
    "sol5_sw_wmean", "sol5_sw_max", "sol5_sw_min", "sol5_sw_spread",
    "sol5_sw_p1", "sol5_sw_p2", "sol5_sw_p3", "sol5_sw_p4", "sol5_sw_p5",
    "sol5_dir_wmean", "sol5_cloud_wmean", "sol5_clear_frac", "sol5_temp_wmean",
    "sol5_sw_day_sum", "sol5_sw_diff_1d",
]

CAL_PAIR_COLS = [
    "cal_is_hol", "cal_is_rest",
    "cal_pair_slot_x_rest", "cal_pair_slot_x_hol",
    "cal_pair_slot_x_dow", "cal_pair_slot_x_month",
    "cal_pair_dow_x_hol", "cal_pair_month_x_rest",
    "cal_pair_prevrest_x_rest",
]

ZERO_HIST_COLS = [
    "zp_lag1d_is_zero", "zp_lag7d_is_zero",
    "zp_lag1d_day_count", "zp_recent7d_count",
    "zp_recent21d_count", "zp_lag1d_min_price",
]

_SOLAR5_CACHE: dict[str, pd.DataFrame] | None = None
_JEPX_CACHE: pd.DataFrame | None = None


def _session() -> requests.Session:
    retry = Retry(
        total=5, connect=5, read=5, status=5, backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": "jepx-solar5-weather/1.0"})
    return s


def _fetch_area_5pt_hourly(session: requests.Session, url: str, area: str, start_date: str, end_date: str) -> pd.DataFrame:
    pts = SOLAR5_STATIONS[area]
    lats = ",".join(f"{p[1]:.4f}" for p in pts)
    lons = ",".join(f"{p[2]:.4f}" for p in pts)
    weights = np.array([p[3] for p in pts], dtype=float)
    weights = weights / weights.sum()

    r = session.get(
        url,
        params={
            "latitude": lats,
            "longitude": lons,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(HOURLY_VARS),
            "timezone": "Asia/Tokyo",
        },
        timeout=(25, 120),
    )
    if not r.ok:
        raise RuntimeError(f"Open-Meteo HTTP {r.status_code} for {area}: {r.text[:200]}")
    payload = r.json()
    if not isinstance(payload, list) or len(payload) != 5:
        raise RuntimeError(f"Unexpected payload shape for {area}")

    times = pd.to_datetime(pd.Series(payload[0]["hourly"]["time"]))
    n = len(times)
    sw_mat = np.zeros((n, 5), dtype=np.float32)
    dir_mat = np.zeros((n, 5), dtype=np.float32)
    cld_mat = np.zeros((n, 5), dtype=np.float32)
    tmp_mat = np.zeros((n, 5), dtype=np.float32)

    for j in range(5):
        hj = payload[j]["hourly"]
        sw_mat[:, j] = pd.to_numeric(pd.Series(hj.get("shortwave_radiation", [np.nan] * n)), errors="coerce").fillna(0.0).to_numpy(np.float32)
        dir_mat[:, j] = pd.to_numeric(pd.Series(hj.get("direct_radiation", [np.nan] * n)), errors="coerce").fillna(0.0).to_numpy(np.float32)
        cld_mat[:, j] = pd.to_numeric(pd.Series(hj.get("cloud_cover", [np.nan] * n)), errors="coerce").fillna(50.0).to_numpy(np.float32)
        tmp_mat[:, j] = pd.to_numeric(pd.Series(hj.get("temperature_2m", [np.nan] * n)), errors="coerce").ffill().bfill().fillna(15.0).to_numpy(np.float32)

    w32 = weights.astype(np.float32)
    df_h = pd.DataFrame({
        "datetime": times,
        "sol5_sw_wmean": (sw_mat @ w32),
        "sol5_sw_max": sw_mat.max(axis=1),
        "sol5_sw_min": sw_mat.min(axis=1),
        "sol5_sw_spread": sw_mat.max(axis=1) - sw_mat.min(axis=1),
        "sol5_sw_p1": sw_mat[:, 0],
        "sol5_sw_p2": sw_mat[:, 1],
        "sol5_sw_p3": sw_mat[:, 2],
        "sol5_sw_p4": sw_mat[:, 3],
        "sol5_sw_p5": sw_mat[:, 4],
        "sol5_dir_wmean": (dir_mat @ w32),
        "sol5_cloud_wmean": (cld_mat @ w32),
        "sol5_clear_frac": ((cld_mat <= 35.0).astype(np.float32) @ w32),
        "sol5_temp_wmean": (tmp_mat @ w32),
    }).dropna(subset=["datetime"]).set_index("datetime").sort_index()

    idx30 = pd.date_range(pd.Timestamp(start_date), pd.Timestamp(end_date) + pd.Timedelta(hours=23, minutes=30), freq="30min")
    df30 = df_h.reindex(df_h.index.union(idx30)).sort_index().interpolate(method="time").reindex(idx30).ffill().bfill()
    df30 = df30.astype(np.float32)
    df30.index.name = "datetime"
    df30 = df30.reset_index()
    df30.insert(1, "area", area)
    return df30


def update_solar5_parquet(backfill: bool = False, hist_start: str = "2024-03-25") -> Path:
    """solar5_weather_9area_30min.parquet をバックフィルまたは直近差分更新する。"""
    global _SOLAR5_CACHE
    today = date.today()
    fut_end = (today + timedelta(days=8)).isoformat()
    recent_start = (today - timedelta(days=10)).isoformat()

    s = _session()
    frames: list[pd.DataFrame] = []
    try:
        if backfill or not SOLAR5_PARQUET.is_file():
            arch_end = (today - timedelta(days=5)).isoformat()
            print(f"[Solar5] 過去履歴バックフィル開始: {hist_start} ～ {arch_end} (9エリア×5地点)")
            for i, ar in enumerate(SOLAR5_STATIONS):
                frames.append(_fetch_area_5pt_hourly(s, ARCHIVE_URL, ar, hist_start, arch_end))
                print(f"  Archive OK: {ar} ({i+1}/9)")
                time.sleep(0.8)
            rec_s = (today - timedelta(days=6)).isoformat()
        else:
            rec_s = recent_start

        print(f"[Solar5] 直近実績＋8日予報取得: {rec_s} ～ {fut_end} (9エリア×5地点)")
        for i, ar in enumerate(SOLAR5_STATIONS):
            frames.append(_fetch_area_5pt_hourly(s, FORECAST_URL, ar, rec_s, fut_end))
            if i < 8:
                time.sleep(0.5)
    finally:
        s.close()

    new_df = pd.concat(frames, ignore_index=True)
    new_df["datetime"] = pd.to_datetime(new_df["datetime"]).dt.floor("30min")

    if SOLAR5_PARQUET.is_file() and not backfill:
        old_df = pd.read_parquet(SOLAR5_PARQUET)
        old_df["datetime"] = pd.to_datetime(old_df["datetime"]).dt.floor("30min")
        merged = pd.concat([old_df, new_df], ignore_index=True)
    else:
        merged = new_df

    merged = merged.drop_duplicates(["datetime", "area"], keep="last").sort_values(["area", "datetime"]).reset_index(drop=True)
    SOLAR5_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(SOLAR5_PARQUET, index=False)
    _SOLAR5_CACHE = None
    print(f"[Solar5] 保存完了: {SOLAR5_PARQUET} ({len(merged):,}行, {merged['datetime'].min()} ～ {merged['datetime'].max()})")
    return SOLAR5_PARQUET


def _load_solar5_by_area() -> dict[str, pd.DataFrame]:
    global _SOLAR5_CACHE
    if _SOLAR5_CACHE is not None:
        return _SOLAR5_CACHE
    if not SOLAR5_PARQUET.is_file():
        _SOLAR5_CACHE = {}
        return _SOLAR5_CACHE
    df = pd.read_parquet(SOLAR5_PARQUET)
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.floor("30min")
    out: dict[str, pd.DataFrame] = {}
    for ar, g in df.groupby("area", sort=False):
        ga = g.drop_duplicates("datetime", keep="last").set_index("datetime").sort_index()
        day_sum = ga["sol5_sw_wmean"].groupby(ga.index.normalize()).transform("sum")
        ga["sol5_sw_day_sum"] = day_sum.astype(np.float32)
        ga["sol5_sw_diff_1d"] = (ga["sol5_sw_wmean"] - ga["sol5_sw_wmean"].shift(48)).fillna(0.0).astype(np.float32)
        out[str(ar)] = ga[SOLAR5_FEATURE_COLS]
    _SOLAR5_CACHE = out
    return out


def compute_pairwise_calendar_df(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """カレンダー特徴量を2つずつ組み合わせたペア特徴量を生成する。"""
    ts = pd.DatetimeIndex(idx)
    slot = (ts.hour * 2 + ts.minute // 30).to_numpy(np.int16)
    dow = ts.dayofweek.to_numpy(np.int16)
    month = ts.month.to_numpy(np.int16)

    min_d = ts.min().normalize() - pd.Timedelta(days=5)
    max_d = ts.max().normalize() + pd.Timedelta(days=5)
    all_days = pd.date_range(min_d, max_d, freq="D")
    hol_dates = {
        d.date()
        for d in all_days
        if jpholiday.is_holiday(d.date())
        or (d.month == 8 and d.day in (13, 14, 15))
        or (d.month == 1 and d.day in (1, 2, 3))
        or (d.month == 12 and d.day in (29, 30, 31))
    }
    d_norm = ts.normalize()
    d_prev = d_norm - pd.Timedelta(days=1)

    is_hol = np.array([1 if d.date() in hol_dates else 0 for d in d_norm], dtype=np.int16)
    is_rest = np.where((dow >= 5) | (is_hol == 1), 1, 0).astype(np.int16)
    prev_hol = np.array([1 if d.date() in hol_dates else 0 for d in d_prev], dtype=np.int16)
    prev_dow = d_prev.dayofweek.to_numpy(np.int16)
    prev_rest = np.where((prev_dow >= 5) | (prev_hol == 1), 1, 0).astype(np.int16)

    return pd.DataFrame({
        "cal_is_hol": is_hol.astype(np.float32),
        "cal_is_rest": is_rest.astype(np.float32),
        "cal_pair_slot_x_rest": (slot * 2 + is_rest).astype(np.float32),
        "cal_pair_slot_x_hol": (slot * 2 + is_hol).astype(np.float32),
        "cal_pair_slot_x_dow": (slot * 7 + dow).astype(np.float32),
        "cal_pair_slot_x_month": (slot * 12 + (month - 1)).astype(np.float32),
        "cal_pair_dow_x_hol": (dow * 2 + is_hol).astype(np.float32),
        "cal_pair_month_x_rest": ((month - 1) * 2 + is_rest).astype(np.float32),
        "cal_pair_prevrest_x_rest": (prev_rest * 2 + is_rest).astype(np.float32),
    }, index=ts)


def _load_jepx_master() -> pd.DataFrame:
    global _JEPX_CACHE
    if _JEPX_CACHE is not None:
        return _JEPX_CACHE
    if not JEPX_MASTER.is_file():
        _JEPX_CACHE = pd.DataFrame()
        return _JEPX_CACHE
    for enc in ("utf-8-sig", "cp932"):
        try:
            jm = pd.read_csv(JEPX_MASTER, encoding=enc, low_memory=False)
            jm["dt"] = pd.to_datetime(jm["受渡日"]) + pd.to_timedelta(
                (pd.to_numeric(jm["時刻コード"]) - 1) * 30, unit="m"
            )
            _JEPX_CACHE = jm.drop_duplicates("dt", keep="last").set_index("dt").sort_index()
            return _JEPX_CACHE
        except UnicodeDecodeError:
            continue
    _JEPX_CACHE = pd.DataFrame()
    return _JEPX_CACHE


def compute_zero_price_history_df(idx: pd.DatetimeIndex, area: str) -> pd.DataFrame:
    """厳密リークゼロ (確定済み D-1 以前のみ使用) の 0.01円発生履歴特徴量を生成する。"""
    ts = pd.DatetimeIndex(idx)
    out = pd.DataFrame(0.0, index=ts, columns=ZERO_HIST_COLS, dtype=np.float32)
    out["zp_lag1d_min_price"] = 10.0

    jm = _load_jepx_master()
    jp = AREA_JP.get(area)
    if jm.empty or not jp:
        return out
    col = f"エリアプライス{jp}(円/kWh)"
    if col not in jm.columns:
        return out

    s = pd.to_numeric(jm[col], errors="coerce").dropna().sort_index()
    if s.empty:
        return out
    z = (s <= 0.02).astype(np.float32)

    out["zp_lag1d_is_zero"] = z.reindex(ts - pd.Timedelta(days=1)).fillna(0.0).to_numpy(np.float32)
    out["zp_lag7d_is_zero"] = z.reindex(ts - pd.Timedelta(days=7)).fillna(0.0).to_numpy(np.float32)

    # 日次集計 (日付 D に対して D-1 以前の確定日次 0.01円コマ数・最安値のみ参照)
    daily_z = z.groupby(z.index.normalize()).sum()
    daily_min = s.groupby(s.index.normalize()).min()
    all_d = pd.date_range(min(daily_z.index.min(), ts.min().normalize() - pd.Timedelta(days=30)), ts.max().normalize(), freq="D")
    dz_full = daily_z.reindex(all_d, fill_value=0.0)
    dmin_full = daily_min.reindex(all_d).ffill().fillna(10.0)

    # shift(1) により対象日当日の実績は一切含まない (D-1, D-7..D-1, D-21..D-1)
    lag1_cnt = dz_full.shift(1).fillna(0.0)
    rec7_cnt = dz_full.shift(1).rolling(7, min_periods=1).sum().fillna(0.0)
    rec21_cnt = dz_full.shift(1).rolling(21, min_periods=1).sum().fillna(0.0)
    lag1_min = dmin_full.shift(1).fillna(10.0)

    d_norm = ts.normalize()
    out["zp_lag1d_day_count"] = lag1_cnt.reindex(d_norm).fillna(0.0).to_numpy(np.float32)
    out["zp_recent7d_count"] = rec7_cnt.reindex(d_norm).fillna(0.0).to_numpy(np.float32)
    out["zp_recent21d_count"] = rec21_cnt.reindex(d_norm).fillna(0.0).to_numpy(np.float32)
    out["zp_lag1d_min_price"] = lag1_min.reindex(d_norm).fillna(10.0).to_numpy(np.float32)
    return out


def build_enhanced_area_features(idx: pd.DatetimeIndex, area: str, include_zero_hist: bool = True) -> pd.DataFrame:
    """指定日時インデックス・エリアに対する 太陽光5地点気象 + カレンダー2変数ペア + ゼロ価格履歴 を結合して返す。"""
    ts = pd.DatetimeIndex(idx)
    parts = [compute_pairwise_calendar_df(ts)]

    sol_map = _load_solar5_by_area()
    if area in sol_map:
        parts.append(sol_map[area].reindex(ts))
    else:
        parts.append(pd.DataFrame(np.nan, index=ts, columns=SOLAR5_FEATURE_COLS, dtype=np.float32))

    if include_zero_hist:
        parts.append(compute_zero_price_history_df(ts, area))

    return pd.concat(parts, axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description="9エリア太陽光集中5地点気象更新スクリプト")
    ap.add_argument("--backfill", action="store_true", help="2024-03-25以降の全履歴＋予報を一括構築")
    ap.add_argument("--update", action="store_true", help="直近10日＋今後8日分を高速差分更新")
    ap.add_argument("--hist-start", default="2024-03-25")
    args = ap.parse_args()
    update_solar5_parquet(backfill=args.backfill or (not SOLAR5_PARQUET.is_file()), hist_start=args.hist_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
