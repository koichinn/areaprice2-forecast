#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""9エリア風力集中地点風速・人口加重気温/HDD・HJKS発電所停止容量・JEPX入札カーブ局所傾き特徴量モジュール。

データソース (すべて一般公開・無料):
1. Open-Meteo (風力集中3地点/エリア wind_speed_100m,10m ＋ 人口集中3都市/エリア temperature_2m,apparent_temperature)
   -> database/天気9エリア/wind_pop_weather_9area_30min.parquet
2. HJKS (発電情報公開システム https://hjks.jepx.or.jp/hjks/outages) 停止・出力低下情報CSV
   -> database/JPEXデータ/data/hjks_area_outage_daily.parquet
   ※厳密リーク防止: 計画外停止は受渡前日 08:30 JST までに開始したもののみカウント。
3. JEPX 価格感応度 / 入札カーブ局所傾き (virtualprice_diff)
   -> database/JPEXデータ/data/jepx_virtualprice_diff_master.parquet
   ※厳密リーク防止: すべて +48コマ (前日 lag1d) シフトし、物理ショック (HDD前日差・風力前日差・HJKS停止前日差) と交差。
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import time
import urllib.parse
from datetime import date, timedelta
from pathlib import Path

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
WP_PARQUET = ROOT / "database" / "天気9エリア" / "wind_pop_weather_9area_30min.parquet"
HJKS_PARQUET = ROOT / "database" / "JPEXデータ" / "data" / "hjks_area_outage_daily.parquet"
VP_PARQUET = ROOT / "database" / "JPEXデータ" / "data" / "jepx_virtualprice_diff_master.parquet"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HJKS_URL = "https://hjks.jepx.or.jp/hjks/outages"

AREAS = ["hokkaido", "tohoku", "tokyo", "chubu", "hokuriku", "kansai", "chugoku", "shikoku", "kyushu"]
AREA_JP_TO_EN = {
    "北海道": "hokkaido", "東北": "tohoku", "東京": "tokyo",
    "中部": "chubu", "北陸": "hokuriku", "関西": "kansai",
    "中国": "chugoku", "四国": "shikoku", "九州": "kyushu",
}
EAST50_AREAS = ["hokkaido", "tohoku", "tokyo"]
WEST60_AREAS = ["chubu", "hokuriku", "kansai", "chugoku", "shikoku", "kyushu"]

# 各エリアの風力発電集中3地点: (地点名, 緯度, 経度, 重み)
WIND_STATIONS: dict[str, list[tuple[str, float, float, float]]] = {
    "hokkaido": [("wakkanai", 45.416, 141.673, 0.40), ("tomamae", 44.310, 141.656, 0.35), ("esashi", 41.869, 140.127, 0.25)],
    "tohoku":   [("rokkasho", 40.966, 141.366, 0.38), ("noshiro", 40.212, 140.027, 0.34), ("iwaki", 37.050, 140.888, 0.28)],
    "tokyo":    [("choshi", 35.735, 140.827, 0.45), ("kamisu", 35.890, 140.665, 0.35), ("katsuura", 35.150, 140.300, 0.20)],
    "chubu":    [("omaezaki", 34.604, 138.213, 0.40), ("tahara", 34.669, 137.265, 0.35), ("tsu", 34.730, 136.509, 0.25)],
    "hokuriku": [("wajima", 37.391, 136.899, 0.40), ("tsuruga", 35.645, 136.056, 0.35), ("nyuzen", 36.937, 137.501, 0.25)],
    "kansai":   [("awaji", 34.376, 134.835, 0.40), ("miyazu", 35.536, 135.196, 0.30), ("gobo", 33.890, 135.153, 0.30)],
    "chugoku":  [("hamada", 34.899, 132.080, 0.38), ("shimonoseki", 33.958, 130.941, 0.34), ("yonago", 35.428, 133.331, 0.28)],
    "shikoku":  [("ikata", 33.492, 132.345, 0.45), ("muroto", 33.249, 134.176, 0.30), ("tosashimizu", 32.779, 132.956, 0.25)],
    "kyushu":   [("matsuura", 33.343, 129.711, 0.36), ("nobeoka", 32.582, 131.665, 0.34), ("minamisatsuma", 31.412, 130.320, 0.30)],
}

# 各エリアの主要人口集中3都市: (地点名, 緯度, 経度, 重み)
POP_STATIONS: dict[str, list[tuple[str, float, float, float]]] = {
    "hokkaido": [("sapporo", 43.062, 141.354, 0.65), ("asahikawa", 43.771, 142.365, 0.20), ("hakodate", 41.769, 140.729, 0.15)],
    "tohoku":   [("sendai", 38.268, 140.869, 0.50), ("niigata", 37.916, 139.036, 0.30), ("koriyama", 37.400, 140.360, 0.20)],
    "tokyo":    [("tokyo", 35.681, 139.767, 0.50), ("yokohama", 35.444, 139.638, 0.30), ("saitama", 35.862, 139.645, 0.20)],
    "chubu":    [("nagoya", 35.182, 136.907, 0.55), ("shizuoka", 34.976, 138.383, 0.25), ("gifu", 35.423, 136.761, 0.20)],
    "hokuriku": [("kanazawa", 36.561, 136.656, 0.42), ("toyama", 36.695, 137.211, 0.38), ("fukui", 36.064, 136.220, 0.20)],
    "kansai":   [("osaka", 34.694, 135.502, 0.55), ("kobe", 34.690, 135.196, 0.25), ("kyoto", 35.012, 135.768, 0.20)],
    "chugoku":  [("hiroshima", 34.385, 132.455, 0.48), ("okayama", 34.655, 133.919, 0.34), ("yamaguchi", 34.178, 131.474, 0.18)],
    "shikoku":  [("matsuyama", 33.839, 132.766, 0.40), ("takamatsu", 34.343, 134.047, 0.35), ("kochi", 33.560, 133.531, 0.25)],
    "kyushu":   [("fukuoka", 33.590, 130.402, 0.50), ("kumamoto", 32.803, 130.708, 0.26), ("kagoshima", 31.597, 130.557, 0.24)],
}

WP_BASE_COLS = [
    "wp_wind100_wmean",
    "wp_wind10_wmean",
    "wp_wind_power_proxy",
    "wp_pop_temp_wmean",
    "wp_pop_apptemp_wmean",
    "wp_pop_hdd14",
    "wp_pop_cdd24",
]
WP_DIFF_COLS = [
    "wp_wind_power_diff1d",
    "wp_pop_temp_diff1d",
    "wp_pop_hdd14_diff1d",
    "wp_pop_hdd14_diff7d",
]
HJKS_COLS = [
    "hjks_total_mw",
    "hjks_thermal_mw",
    "hjks_nuclear_mw",
    "hjks_unplanned_mw",
    "hjks_diff1d_mw",
    "hjks_thermal_diff1d_mw",
    "hjks_diff7d_mw",
    "hjks_east50_thermal_mw",
    "hjks_east50_diff1d_mw",
    "hjks_west60_thermal_mw",
    "hjks_west60_diff1d_mw",
    "hjks_nat_thermal_mw",
    "hjks_nat_diff1d_mw",
]
VP_COLS = [
    "vp_buy1000_l1",
    "vp_buy5000_l1",
    "vp_sell1000_l1",
    "vp_sell5000_l1",
    "vp_steepness_l1",
    "vp_asym_l1",
    "vp_slope_x_hdd_diff1d",
    "vp_slope_x_wind_diff1d",
    "vp_slope_x_hjks_diff1d",
]
WPHV_FEATURE_COLS = WP_BASE_COLS + WP_DIFF_COLS + HJKS_COLS + VP_COLS

_WP_CACHE: dict[str, pd.DataFrame] | None = None
_WP_MTIME: float = -1.0
_HJKS_CACHE: dict[str, pd.DataFrame] | None = None
_HJKS_MTIME: float = -1.0
_VP_CACHE: pd.DataFrame | None = None
_VP_MTIME: float = -1.0


def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=1.2, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET", "POST"])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    return s


def _parse_open_meteo_batch(payload, stations: list[tuple[str, float, float, float]], vars_keep: list[str]) -> list[pd.DataFrame]:
    items = payload if isinstance(payload, list) else [payload]
    out = []
    for item in items:
        h = item.get("hourly", {})
        dts = pd.to_datetime(pd.Series(h.get("time", []), dtype="object"), errors="coerce")
        df = pd.DataFrame({"dt": dts})
        for v in vars_keep:
            df[v] = pd.to_numeric(pd.Series(h.get(v, [np.nan] * len(df)), dtype="float64"), errors="coerce")
        out.append(df.dropna(subset=["dt"]).set_index("dt").sort_index())
    while len(out) < len(stations):
        out.append(out[-1].copy())
    return out


def _aggregate_area_wp(wind_dfs: list[pd.DataFrame], wind_w: list[float], pop_dfs: list[pd.DataFrame], pop_w: list[float], area: str) -> pd.DataFrame:
    idx_h = wind_dfs[0].index
    for d in wind_dfs[1:] + pop_dfs:
        idx_h = idx_h.intersection(d.index)
    idx_h = idx_h.sort_values()
    if idx_h.empty:
        return pd.DataFrame()

    ww = np.asarray(wind_w, dtype=float)
    ww = ww / ww.sum()
    pw = np.asarray(pop_w, dtype=float)
    pw = pw / pw.sum()

    w100_mat = np.column_stack([d.reindex(idx_h)["wind_speed_100m"].to_numpy(float) for d in wind_dfs])
    w10_mat = np.column_stack([d.reindex(idx_h)["wind_speed_10m"].to_numpy(float) for d in wind_dfs])
    wp_proxy_mat = np.where(w100_mat >= 3.0, np.clip(w100_mat, 3.0, 15.0) ** 3 / 1000.0, 0.0)
    t_mat = np.column_stack([d.reindex(idx_h)["temperature_2m"].to_numpy(float) for d in pop_dfs])
    at_mat = np.column_stack([d.reindex(idx_h)["apparent_temperature"].to_numpy(float) for d in pop_dfs])

    w100_m = np.nansum(w100_mat * ww, axis=1)
    w10_m = np.nansum(w10_mat * ww, axis=1)
    wp_proxy = np.nansum(wp_proxy_mat * ww, axis=1)
    t_m = np.nansum(t_mat * pw, axis=1)
    at_m = np.nansum(at_mat * pw, axis=1)

    hdf = pd.DataFrame({
        "wp_wind100_wmean": w100_m,
        "wp_wind10_wmean": w10_m,
        "wp_wind_power_proxy": wp_proxy,
        "wp_pop_temp_wmean": t_m,
        "wp_pop_apptemp_wmean": at_m,
    }, index=idx_h)

    idx30 = pd.date_range(idx_h.min(), idx_h.max() + pd.Timedelta(minutes=30), freq="30min")
    df30 = hdf.reindex(hdf.index.union(idx30)).sort_index().interpolate(method="time").reindex(idx30).ffill().bfill()
    df30["wp_pop_hdd14"] = np.maximum(0.0, 14.0 - df30["wp_pop_temp_wmean"])
    df30["wp_pop_cdd24"] = np.maximum(0.0, df30["wp_pop_temp_wmean"] - 24.0)
    for c in WP_BASE_COLS:
        df30[c] = df30[c].astype(np.float32)
    df30["datetime"] = idx30
    df30["area"] = area
    return df30.reset_index(drop=True)[["datetime", "area"] + WP_BASE_COLS]


def update_wind_pop_parquet(backfill: bool = False, hist_start: str = "2024-03-25") -> Path:
    sess = _make_session()
    today = date.today()
    arch_end = today - timedelta(days=2)
    frames: list[pd.DataFrame] = []

    print(f"[WindPop] 取得開始 (backfill={backfill}, hist_start={hist_start})", flush=True)
    for ar in AREAS:
        w_st = WIND_STATIONS[ar]
        p_st = POP_STATIONS[ar]
        w_lats = ",".join(f"{x[1]:.3f}" for x in w_st)
        w_lons = ",".join(f"{x[2]:.3f}" for x in w_st)
        w_ws = [x[3] for x in w_st]
        p_lats = ",".join(f"{x[1]:.3f}" for x in p_st)
        p_lons = ",".join(f"{x[2]:.3f}" for x in p_st)
        p_ws = [x[3] for x in p_st]

        w_parts, p_parts = [], []
        if backfill or (not WP_PARQUET.is_file()):
            r_wa = sess.get(ARCHIVE_URL, params={
                "latitude": w_lats, "longitude": w_lons,
                "start_date": hist_start, "end_date": arch_end.strftime("%Y-%m-%d"),
                "hourly": "wind_speed_100m,wind_speed_10m", "wind_speed_unit": "ms", "timezone": "Asia/Tokyo",
            }, timeout=60)
            r_wa.raise_for_status()
            w_parts.append(_parse_open_meteo_batch(r_wa.json(), w_st, ["wind_speed_100m", "wind_speed_10m"]))
            time.sleep(0.35)

            r_pa = sess.get(ARCHIVE_URL, params={
                "latitude": p_lats, "longitude": p_lons,
                "start_date": hist_start, "end_date": arch_end.strftime("%Y-%m-%d"),
                "hourly": "temperature_2m,apparent_temperature", "timezone": "Asia/Tokyo",
            }, timeout=60)
            r_pa.raise_for_status()
            p_parts.append(_parse_open_meteo_batch(r_pa.json(), p_st, ["temperature_2m", "apparent_temperature"]))
            time.sleep(0.35)

        r_wf = sess.get(FORECAST_URL, params={
            "latitude": w_lats, "longitude": w_lons,
            "hourly": "wind_speed_100m,wind_speed_10m", "wind_speed_unit": "ms",
            "past_days": 10, "forecast_days": 8, "timezone": "Asia/Tokyo",
        }, timeout=30)
        r_wf.raise_for_status()
        w_parts.append(_parse_open_meteo_batch(r_wf.json(), w_st, ["wind_speed_100m", "wind_speed_10m"]))
        time.sleep(0.25)

        r_pf = sess.get(FORECAST_URL, params={
            "latitude": p_lats, "longitude": p_lons,
            "hourly": "temperature_2m,apparent_temperature",
            "past_days": 10, "forecast_days": 8, "timezone": "Asia/Tokyo",
        }, timeout=30)
        r_pf.raise_for_status()
        p_parts.append(_parse_open_meteo_batch(r_pf.json(), p_st, ["temperature_2m", "apparent_temperature"]))
        time.sleep(0.25)

        wind_merged = [pd.concat([p[i] for p in w_parts]).sort_index() for i in range(len(w_st))]
        wind_merged = [df[~df.index.duplicated(keep="last")] for df in wind_merged]
        pop_merged = [pd.concat([p[i] for p in p_parts]).sort_index() for i in range(len(p_st))]
        pop_merged = [df[~df.index.duplicated(keep="last")] for df in pop_merged]

        ar_df = _aggregate_area_wp(wind_merged, w_ws, pop_merged, p_ws, ar)
        frames.append(ar_df)
        print(f"  OK {ar:8s}: {len(ar_df):,} 行 ({ar_df['datetime'].min()} .. {ar_df['datetime'].max()})", flush=True)

    new_df = pd.concat(frames, ignore_index=True)
    if (not backfill) and WP_PARQUET.is_file():
        old_df = pd.read_parquet(WP_PARQUET)
        old_df["datetime"] = pd.to_datetime(old_df["datetime"])
        merged = pd.concat([old_df, new_df], ignore_index=True)
        merged = merged.drop_duplicates(["datetime", "area"], keep="last").sort_values(["area", "datetime"]).reset_index(drop=True)
    else:
        merged = new_df.sort_values(["area", "datetime"]).reset_index(drop=True)

    WP_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(WP_PARQUET, index=False)
    print(f"[WindPop] 保存完了: {WP_PARQUET} rows={len(merged):,}", flush=True)
    return WP_PARQUET


def update_hjks_outages_parquet(hist_start: str = "2024-03-25") -> Path:
    sess = _make_session()
    print("[HJKS] 発電所停止情報CSVを取得中...", flush=True)
    r_get = sess.get(HJKS_URL, timeout=25)
    r_get.raise_for_status()
    m_csrf = re.search(r'name="_csrf"\s+value="([^"]+)"', r_get.text)
    if not m_csrf:
        raise RuntimeError("HJKS CSRFトークンの取得に失敗しました")
    csrf = m_csrf.group(1)

    post_data = {
        "_csrf": csrf, "csv": "csv", "area": "", "company": "", "plantcd": "", "name": "",
        "format": "", "unitname": "", "maintemode": "", "assortment": "", "startdtfrom": "", "startdtto": "",
    }
    r_post = sess.post(HJKS_URL, data=post_data, headers={"Referer": HJKS_URL}, timeout=60)
    r_post.raise_for_status()
    raw = r_post.content
    if len(raw) < 1000:
        raise RuntimeError(f"HJKS CSVサイズが小さすぎます: {len(raw)} bytes")

    df = pd.read_csv(io.BytesIO(raw), encoding="cp932", index_col=False, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    print(f"  [HJKS] 取得行数: {len(df):,} 列={list(df.columns)[:12]}", flush=True)

    df["area"] = df["エリア"].astype(str).str.strip().map(AREA_JP_TO_EN)
    df = df.dropna(subset=["area"]).copy()

    df["start_dt"] = pd.to_datetime(df["停止日時"].astype(str).str.strip(), format="mixed", errors="coerce")
    df["restart_dt"] = pd.to_datetime(df["復旧予定日"].astype(str).str.strip(), format="mixed", errors="coerce")
    df["updated_dt"] = pd.to_datetime(df["最終更新日時"].astype(str).str.strip(), format="mixed", errors="coerce") if "最終更新日時" in df.columns else pd.NaT

    # 9999/12/26 等のプレースホルダ停止日時は除外し、開始日時が実在する行のみ保持
    df = df[df["start_dt"].notna() & (df["start_dt"].dt.year >= 2015) & (df["start_dt"].dt.year <= 2035)].copy()
    # 復旧予定日が 2099年以降・未定なら継続中 (NaT) として扱う
    df.loc[df["restart_dt"].notna() & (df["restart_dt"].dt.year >= 2099), "restart_dt"] = pd.NaT

    # 重複修正エントリの排除 (最新更新のみ保持)
    df = df.sort_values("updated_dt", na_position="first").drop_duplicates(
        ["area", "発電所コード", "ユニット名", "start_dt"], keep="last"
    ).copy()

    cap_kw = pd.to_numeric(df["認可出力"], errors="coerce").fillna(0.0)
    down_kw = pd.to_numeric(df["低下量"], errors="coerce").fillna(0.0)
    is_derate = df["停止区分"].astype(str).str.contains("出力低下", na=False)
    mw = np.where(is_derate & (down_kw > 0), down_kw / 1000.0, cap_kw / 1000.0)
    mw = np.clip(mw, 0.0, 2000.0)  # 単機異常値ガード

    fmt_s = df["発電形式"].astype(str)
    kind_s = df["停止区分"].astype(str) + " " + df["種別"].astype(str)
    df["mw"] = mw
    df["is_thermal"] = fmt_s.str.contains("火力", na=False)
    df["is_nuclear"] = fmt_s.str.contains("原子力", na=False)
    df["is_unplanned"] = kind_s.str.contains("計画外|設備故障", na=False)

    # 厳密リークゼロの日次集計 (計画外停止は受渡前日 08:30 JST より前に開始したもののみ計上)
    end_d = pd.Timestamp.today().normalize() + pd.Timedelta(days=7)
    all_dates = pd.date_range(pd.Timestamp(hist_start), end_d, freq="D")

    start_ns = df["start_dt"].to_numpy(dtype="datetime64[ns]")
    start_day_ns = df["start_dt"].dt.normalize().to_numpy(dtype="datetime64[ns]")
    has_restart = df["restart_dt"].notna().to_numpy(bool)
    restart_day_ns = df["restart_dt"].dt.normalize().fillna(pd.Timestamp("2099-12-31")).to_numpy(dtype="datetime64[ns]")
    is_unp = df["is_unplanned"].to_numpy(bool)
    is_thm = df["is_thermal"].to_numpy(bool)
    is_nuc = df["is_nuclear"].to_numpy(bool)
    mw_arr = df["mw"].to_numpy(float)
    ar_arr = df["area"].to_numpy(str)

    ar_idx_map = {ar: np.where(ar_arr == ar)[0] for ar in AREAS}
    daily_rows = []
    for D in all_dates:
        d_ns = np.datetime64(D.to_datetime64())
        gate_ns = np.datetime64((D - pd.Timedelta(days=1) + pd.Timedelta(hours=8, minutes=30)).to_datetime64())
        active_base = (~has_restart) | (restart_day_ns >= d_ns)
        active = active_base & np.where(is_unp, start_ns <= gate_ns, start_day_ns <= d_ns)
        for ar in AREAS:
            idxs = ar_idx_map[ar]
            m = active[idxs]
            if m.any():
                sub_i = idxs[m]
                tot = float(mw_arr[sub_i].sum())
                thm = float(mw_arr[sub_i][is_thm[sub_i]].sum())
                nuc = float(mw_arr[sub_i][is_nuc[sub_i]].sum())
                unp = float(mw_arr[sub_i][is_unp[sub_i]].sum())
            else:
                tot = thm = nuc = unp = 0.0
            daily_rows.append({
                "date": D, "area": ar,
                "hjks_total_mw": tot, "hjks_thermal_mw": thm,
                "hjks_nuclear_mw": nuc, "hjks_unplanned_mw": unp,
            })

    out = pd.DataFrame(daily_rows).sort_values(["area", "date"]).reset_index(drop=True)
    # 因果的 1日差 / 7日差
    out["hjks_diff1d_mw"] = out.groupby("area")["hjks_total_mw"].diff(1).fillna(0.0)
    out["hjks_thermal_diff1d_mw"] = out.groupby("area")["hjks_thermal_mw"].diff(1).fillna(0.0)
    out["hjks_diff7d_mw"] = out.groupby("area")["hjks_total_mw"].diff(7).fillna(0.0)

    # 広域 (East 50Hz / West 60Hz / 全国) 火力停止集計
    piv_thm = out.pivot(index="date", columns="area", values="hjks_thermal_mw").fillna(0.0)
    e50 = piv_thm[EAST50_AREAS].sum(axis=1)
    w60 = piv_thm[WEST60_AREAS].sum(axis=1)
    nat = piv_thm.sum(axis=1)
    reg_df = pd.DataFrame({
        "date": piv_thm.index,
        "hjks_east50_thermal_mw": e50.to_numpy(float),
        "hjks_east50_diff1d_mw": e50.diff(1).fillna(0.0).to_numpy(float),
        "hjks_west60_thermal_mw": w60.to_numpy(float),
        "hjks_west60_diff1d_mw": w60.diff(1).fillna(0.0).to_numpy(float),
        "hjks_nat_thermal_mw": nat.to_numpy(float),
        "hjks_nat_diff1d_mw": nat.diff(1).fillna(0.0).to_numpy(float),
    })
    out = out.merge(reg_df, on="date", how="left")
    for c in HJKS_COLS:
        out[c] = out[c].astype(np.float32)

    HJKS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(HJKS_PARQUET, index=False)
    print(f"[HJKS] 保存完了: {HJKS_PARQUET} rows={len(out):,} range={out['date'].min().date()}..{out['date'].max().date()}", flush=True)
    recent = out[out["date"] >= pd.Timestamp.today().normalize() - pd.Timedelta(days=1)].groupby("date")[["hjks_thermal_mw", "hjks_east50_thermal_mw", "hjks_nat_thermal_mw"]].mean()
    print(recent.round(0).to_string(), flush=True)
    return HJKS_PARQUET


def update_virtualprice_master() -> Path:
    sess = _make_session()
    today = date.today()
    fy = today.year if today.month >= 4 else today.year - 1
    q = urllib.parse.urlencode({"dir": "virtualprice_diff", "file": f"virtualprice_diff_{fy}.csv"}).encode()
    r = sess.post(
        f"https://www.jepx.jp/_download.php?timestamp={int(time.time() * 1000)}",
        data=q,
        headers={"Referer": "https://www.jepx.jp/electricpower/market-data/spot/virtualprice.html"},
        timeout=30,
    )
    if r.ok and len(r.content) > 500:
        dl = pd.read_csv(io.BytesIO(r.content), encoding="cp932", low_memory=False)
        dl["dt"] = pd.to_datetime(dl["年月日"], format="mixed", errors="coerce") + pd.to_timedelta(
            (pd.to_numeric(dl["時刻コード"], errors="coerce") - 1) * 30, unit="m"
        )
        rename_map = {
            "売500MW": "vp_sell500", "買500MW": "vp_buy500",
            "売1000MW": "vp_sell1000", "買1000MW": "vp_buy1000",
            "売5000MW": "vp_sell5000", "買5000MW": "vp_buy5000",
        }
        dl = dl.rename(columns=rename_map)
        keep_cols = ["dt"] + list(rename_map.values())
        for c in rename_map.values():
            dl[c] = pd.to_numeric(dl[c], errors="coerce")
        dl = dl[keep_cols].dropna(subset=["dt"])
        if VP_PARQUET.is_file():
            old = pd.read_parquet(VP_PARQUET)
            old["dt"] = pd.to_datetime(old["dt"])
            merged = pd.concat([old, dl], ignore_index=True).drop_duplicates("dt", keep="last").sort_values("dt").reset_index(drop=True)
        else:
            merged = dl.drop_duplicates("dt", keep="last").sort_values("dt").reset_index(drop=True)
        VP_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(VP_PARQUET, index=False)
        print(f"[VP] 更新完了: {VP_PARQUET} rows={len(merged):,} max={merged['dt'].max()}", flush=True)
    return VP_PARQUET


def _load_wp_by_area() -> dict[str, pd.DataFrame]:
    global _WP_CACHE, _WP_MTIME
    if not WP_PARQUET.is_file():
        return {}
    mt = WP_PARQUET.stat().st_mtime
    if _WP_CACHE is not None and mt == _WP_MTIME:
        return _WP_CACHE
    df = pd.read_parquet(WP_PARQUET)
    df["datetime"] = pd.to_datetime(df["datetime"])
    out = {}
    for ar, g in df.groupby("area", sort=False):
        out[str(ar)] = g.drop_duplicates("datetime", keep="last").set_index("datetime").sort_index()[WP_BASE_COLS]
    _WP_CACHE = out
    _WP_MTIME = mt
    return out


def _load_hjks_by_area() -> dict[str, pd.DataFrame]:
    global _HJKS_CACHE, _HJKS_MTIME
    if not HJKS_PARQUET.is_file():
        return {}
    mt = HJKS_PARQUET.stat().st_mtime
    if _HJKS_CACHE is not None and mt == _HJKS_MTIME:
        return _HJKS_CACHE
    df = pd.read_parquet(HJKS_PARQUET)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    out = {}
    for ar, g in df.groupby("area", sort=False):
        out[str(ar)] = g.drop_duplicates("date", keep="last").set_index("date").sort_index()[HJKS_COLS]
    _HJKS_CACHE = out
    _HJKS_MTIME = mt
    return out


def _load_vp_indexed() -> pd.DataFrame:
    global _VP_CACHE, _VP_MTIME
    if not VP_PARQUET.is_file():
        return pd.DataFrame()
    mt = VP_PARQUET.stat().st_mtime
    if _VP_CACHE is not None and mt == _VP_MTIME:
        return _VP_CACHE
    df = pd.read_parquet(VP_PARQUET)
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.dropna(subset=["dt"]).drop_duplicates("dt", keep="last").set_index("dt").sort_index()
    _VP_CACHE = df
    _VP_MTIME = mt
    return df


def build_wind_pop_hjks_vp_features(idx: pd.DatetimeIndex, area: str) -> pd.DataFrame:
    """指定日時インデックス・エリアに対する 風力風速・人口気温/HDD・HJKS停止・JEPX入札傾き＆ショック交差特徴量を返す。"""
    ts = pd.DatetimeIndex(pd.to_datetime(idx))
    out = pd.DataFrame(np.nan, index=ts, columns=WPHV_FEATURE_COLS, dtype=np.float32)

    # 1. Wind & Pop weather + causal diffs
    wp_map = _load_wp_by_area()
    if area in wp_map:
        wdf = wp_map[area]
        cur = wdf.reindex(ts)
        p1 = wdf.reindex(ts - pd.Timedelta(days=1))
        p7 = wdf.reindex(ts - pd.Timedelta(days=7))
        for c in WP_BASE_COLS:
            out[c] = cur[c].to_numpy(np.float32)
        out["wp_wind_power_diff1d"] = (cur["wp_wind_power_proxy"].to_numpy(np.float32) - p1["wp_wind_power_proxy"].to_numpy(np.float32))
        out["wp_pop_temp_diff1d"] = (cur["wp_pop_temp_wmean"].to_numpy(np.float32) - p1["wp_pop_temp_wmean"].to_numpy(np.float32))
        out["wp_pop_hdd14_diff1d"] = (cur["wp_pop_hdd14"].to_numpy(np.float32) - p1["wp_pop_hdd14"].to_numpy(np.float32))
        out["wp_pop_hdd14_diff7d"] = (cur["wp_pop_hdd14"].to_numpy(np.float32) - p7["wp_pop_hdd14"].to_numpy(np.float32))

    # 2. HJKS daily outages (strictly causal)
    hj_map = _load_hjks_by_area()
    if area in hj_map:
        hdf = hj_map[area]
        d_norm = ts.normalize()
        hcur = hdf.reindex(d_norm)
        for c in HJKS_COLS:
            out[c] = hcur[c].to_numpy(np.float32)

    # 3. JEPX bid-curve / virtualprice_diff lag1d (+48 slots, strictly known at D-1 08:30!)
    vp = _load_vp_indexed()
    if not vp.empty:
        p1_ts = ts - pd.Timedelta(days=1)
        v1 = vp.reindex(p1_ts)
        b1k = pd.to_numeric(v1.get("vp_buy1000"), errors="coerce").to_numpy(np.float32)
        b5k = pd.to_numeric(v1.get("vp_buy5000"), errors="coerce").to_numpy(np.float32)
        s1k = pd.to_numeric(v1.get("vp_sell1000"), errors="coerce").to_numpy(np.float32)
        s5k = pd.to_numeric(v1.get("vp_sell5000"), errors="coerce").to_numpy(np.float32)
        steep = b1k - s1k
        out["vp_buy1000_l1"] = b1k
        out["vp_buy5000_l1"] = b5k
        out["vp_sell1000_l1"] = s1k
        out["vp_sell5000_l1"] = s5k
        out["vp_steepness_l1"] = steep
        out["vp_asym_l1"] = b1k + s1k

        steep_c = np.clip(np.nan_to_num(steep, nan=0.0), 0.0, 25.0)
        hdd_d1 = np.nan_to_num(out["wp_pop_hdd14_diff1d"].to_numpy(np.float32), nan=0.0)
        wnd_d1 = np.nan_to_num(out["wp_wind_power_diff1d"].to_numpy(np.float32), nan=0.0)
        hj_d1 = np.nan_to_num(out["hjks_thermal_diff1d_mw"].to_numpy(np.float32), nan=0.0) / 1000.0
        out["vp_slope_x_hdd_diff1d"] = (steep_c * hdd_d1).astype(np.float32)
        out["vp_slope_x_wind_diff1d"] = (steep_c * (-wnd_d1)).astype(np.float32)
        out["vp_slope_x_hjks_diff1d"] = (steep_c * hj_d1).astype(np.float32)

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="風力風速・人口気温/HDD・HJKS停止・入札傾き特徴量マスター更新")
    ap.add_argument("--backfill", action="store_true", help="2024-03-25以降の全履歴を一括構築")
    ap.add_argument("--update", action="store_true", help="直近分＋予報を差分更新")
    ap.add_argument("--hist-start", default="2024-03-25")
    args = ap.parse_args()

    do_backfill = args.backfill or (not WP_PARQUET.is_file())
    update_wind_pop_parquet(backfill=do_backfill, hist_start=args.hist_start)
    try:
        update_hjks_outages_parquet(hist_start=args.hist_start)
    except Exception as e:
        print(f"WARN [HJKS] 更新失敗 (既存データで続行): {e}", flush=True)
    try:
        update_virtualprice_master()
    except Exception as e:
        print(f"WARN [VP] 更新失敗 (既存データで続行): {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
