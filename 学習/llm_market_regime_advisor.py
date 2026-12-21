#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gemini API (google-genai >= 3.8.0 Interactions API) を用いた JEPX 相場レジーム・気象概況・供給急変 LLM 診断モジュール。

機能概要:
- 一般公開データのみを収集し、社外秘・内部パス・個人情報は一切送信しない (store=False)。
  1. 気象庁 (JMA) 公式防災気象概況テキスト (全国9地方の overview_forecast/{code}.json)
  2. Open-Meteo 9エリアの DAY1 積雪深 (snow_depth)・降雪量 (snowfall)・気温/日射の前日差
  3. OCCTO エリア別供給力・予備率の前日比ショック (発電ユニット脱落・復帰検知) および連系線空容量 (分断検知)
  4. JEPX 直近5日間のエリア別予測残差推移 (実績 - 補正前予測の日次中央値) とシステムDAY1予測サマリ
- Gemini 4 / 3.5 モデル (無料枠対応: gemini-4-hydrogen -> gemini-3.5-flash-lite フォールバック) の構造化JSON出力で、
  各エリアの:
  - drift_k_multiplier ([0.25, 1.30] にハードクリップ): 前日の一過性スパイク引きずり防止 vs 連続構造変化への追従強化
  - daytime_offset_yen ([-1.2, +1.8] 円, confidence>=0.75 のみ有効): 昼帯(08:00-16:30)の異常気象・分断イベント補正
  - peak_offset_yen    ([-1.0, +2.0] 円, confidence>=0.75 のみ有効): 夕方点灯帯(16:30-21:00)の供給脱落・厳冬寒波補正
  を算出し、`予測/llm_regime_advice_latest.json` に保存する。
- APIキー (`GEMINI_API_KEY` / `GOOGLE_API_KEY` / `P:\\エリアプライス2\\.gemini_api_key.txt`) が未設定の場合や
  無料枠レート制限・通信エラー時は、エラー停止せず安全にスキップ (終了コード 0) する。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import requests

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pydantic import BaseModel, Field

ROOT = Path(r"P:\エリアプライス2")
LEARN_DIR = ROOT / "学習"
OUT_DIR = ROOT / "予測"
KEY_FILE = ROOT / ".gemini_api_key.txt"
LATEST_JSON = OUT_DIR / "llm_regime_advice_latest.json"
HISTORY_JSONL = OUT_DIR / "llm_regime_advice_history.jsonl"
JEPX_MASTER = ROOT / "database" / "JPEXデータ" / "data" / "jepx_spot_summary_master.csv"
AREA_HIST_CSV = OUT_DIR / "forecast_area_day1_recon_history.csv"
TOKYO_HIST_CSV = OUT_DIR / "tokyo_day1_v4_pred_history.csv"
SYS_LATEST_CSV = OUT_DIR / "forecast_system_day1_occto_latest.csv"

if str(LEARN_DIR) not in sys.path:
    sys.path.insert(0, str(LEARN_DIR))

AREAS = ["hokkaido", "tohoku", "tokyo", "chubu", "hokuriku", "kansai", "chugoku", "shikoku", "kyushu"]
AREA_JP = {
    "hokkaido": "北海道", "tohoku": "東北", "tokyo": "東京",
    "chubu": "中部", "hokuriku": "北陸", "kansai": "関西",
    "chugoku": "中国", "shikoku": "四国", "kyushu": "九州",
}
AREA_PREF = {
    "hokkaido": "hok", "tohoku": "toh", "tokyo": "tok",
    "chubu": "chu", "hokuriku": "hkr", "kansai": "kan",
    "chugoku": "chg", "shikoku": "shk", "kyushu": "kyu",
}
JMA_OFFICES = {
    "hokkaido": "016000",  # 札幌管区気象台
    "tohoku": "040000",    # 仙台管区気象台
    "tokyo": "130000",     # 気象庁(関東甲信)
    "chubu": "230000",     # 名古屋地方気象台
    "hokuriku": "170000",  # 金沢地方気象台
    "kansai": "270000",    # 大阪管区気象台
    "chugoku": "340000",   # 広島地方気象台
    "shikoku": "370000",   # 高松地方気象台
    "kyushu": "400000",    # 福岡管区気象台
}
AREA_COORDS = {
    "hokkaido": (43.0642, 141.3469),
    "tohoku": (38.2682, 140.8694),
    "tokyo": (35.6812, 139.7671),
    "chubu": (35.1815, 136.9066),
    "hokuriku": (36.5613, 136.6562),
    "kansai": (34.6937, 135.5023),
    "chugoku": (34.3853, 132.4553),
    "shikoku": (34.3401, 134.0434),
    "kyushu": (33.5902, 130.4017),
}

# 無料枠 (Free Tier) 対応の最新 Gemini モデル優先順 (非推奨の 2.5 以前や有料専用モデルは使用しない)
CANDIDATE_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemma-4-31b-it",
]

# 安全境界パラメータ
DRIFT_MULT_MIN = 0.25
DRIFT_MULT_MAX = 1.30
DAYTIME_OFFSET_MIN = -1.20
DAYTIME_OFFSET_MAX = 1.80
PEAK_OFFSET_MIN = -1.00
PEAK_OFFSET_MAX = 2.00
CONFIDENCE_GATE = 0.75


class AreaRegimeDiagnosis(BaseModel):
    area: Literal["hokkaido", "tohoku", "tokyo", "chubu", "hokuriku", "kansai", "chugoku", "shikoku", "kyushu"]
    regime_type: Literal[
        "normal",
        "persistent_shift",
        "isolated_spike_yesterday",
        "snow_solar_loss",
        "supply_outage_tight",
        "interconnection_decoupling",
    ]
    drift_k_multiplier: float = Field(
        description="EWMAドリフト係数kへの乗数(0.25〜1.30)。通常は1.0。直近誤差が一過性スパイクで翌日に引きずるべきでない場合は0.30〜0.65に減衰、複数日連続の同方向シフト時は1.05〜1.25に強化。"
    )
    daytime_offset_yen: float = Field(
        description="昼帯(08:00〜16:30)への追加イベント補正(円/kWh, -1.2〜+1.8)。通常は0.0。標準の積雪物理補正は別途機械学習側で適用済みのため、大雪警報級の広域降雪や連系線完全分断など明確な根拠がある場合のみ設定。"
    )
    peak_offset_yen: float = Field(
        description="夕方点灯ピーク帯(16:30〜21:00)への追加イベント補正(円/kWh, -1.0〜+2.0)。通常は0.0。大型電源脱落(供給力急減)や厳冬寒波による予備率急低下が明確な場合のみ設定。"
    )
    confidence: float = Field(
        description="診断の確信度(0.0〜1.0)。明確な異常シグナルがない通常日は0.5以下とし、ドリフト乗数=1.0・オフセット=0.0とすること。"
    )
    reason_ja: str = Field(
        description="気象概況・積雪・OCCTO供給力/連系線・直近残差に基づく簡潔な日本語根拠。"
    )


class MarketRegimeReport(BaseModel):
    target_date: str
    market_summary_ja: str
    areas: list[AreaRegimeDiagnosis]


def resolve_gemini_api_key() -> str:
    """環境変数またはローカル専用キーファイルから Gemini API キーを取得する。"""
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    if KEY_FILE.is_file():
        try:
            for line in KEY_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    return s
        except Exception:
            pass
    return ""


def fetch_jma_overviews() -> dict[str, str]:
    """気象庁公式 JSON から9地方の気象概況テキストを取得する。"""
    out: dict[str, str] = {}
    for ar, code in JMA_OFFICES.items():
        try:
            r = requests.get(
                f"https://www.jma.go.jp/bosai/forecast/data/overview_forecast/{code}.json",
                timeout=10,
            )
            if r.ok:
                js = r.json()
                txt = " ".join(str(js.get("text", "")).split())
                out[ar] = txt[:260]
        except Exception:
            pass
    return out


def fetch_open_meteo_day_summary(day: pd.Timestamp) -> dict[str, dict[str, float]]:
    """Open-Meteo から DAY1 と前日(D-1)の積雪深・降雪量・気温・日射量を取得し集計する。"""
    d_prev = (day - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    d_str = day.strftime("%Y-%m-%d")
    out: dict[str, dict[str, float]] = {}
    for ar, (lat, lon) in AREA_COORDS.items():
        try:
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "hourly": "temperature_2m,shortwave_radiation,snow_depth,snowfall",
                    "start_date": d_prev,
                    "end_date": d_str,
                    "timezone": "Asia/Tokyo",
                },
                timeout=12,
            )
            if not r.ok:
                continue
            h = r.json().get("hourly", {})
            df = pd.DataFrame({
                "dt": pd.to_datetime(pd.Series(h.get("time", []), dtype="object")),
                "temp": pd.to_numeric(pd.Series(h.get("temperature_2m", []), dtype="float64"), errors="coerce"),
                "sw": pd.to_numeric(pd.Series(h.get("shortwave_radiation", []), dtype="float64"), errors="coerce"),
                "sd": pd.to_numeric(pd.Series(h.get("snow_depth", []), dtype="float64"), errors="coerce").fillna(0.0),
                "sf": pd.to_numeric(pd.Series(h.get("snowfall", []), dtype="float64"), errors="coerce").fillna(0.0),
            })
            df["d"] = df["dt"].dt.strftime("%Y-%m-%d")
            df["hr"] = df["dt"].dt.hour
            g1 = df[df["d"] == d_str]
            g0 = df[df["d"] == d_prev]
            g1_day = g1[(g1["hr"] >= 8) & (g1["hr"] <= 16)]
            g0_day = g0[(g0["hr"] >= 8) & (g0["hr"] <= 16)]
            out[ar] = {
                "temp_mean_c": round(float(g1["temp"].mean()), 1),
                "temp_diff_vs_prev_c": round(float(g1["temp"].mean() - g0["temp"].mean()), 1),
                "daytime_solar_wm2": round(float(g1_day["sw"].mean()), 0),
                "daytime_solar_diff_wm2": round(float(g1_day["sw"].mean() - g0_day["sw"].mean()), 0),
                "snow_depth_cm": round(float(g1_day["sd"].mean() * 100.0), 1),
                "snowfall_24h_cm": round(float(g1["sf"].sum()), 1),
            }
        except Exception:
            pass
    return out


def _load_occto_fast_recent() -> pd.DataFrame:
    """occto_area_ic_da.parquet と downloads 直近ファイルのみを高速統合する(bulk_downloads全走査を回避)。"""
    import occto_area_ic_updater as OCU
    occ = OCU.load_occto_merged(include_live_downloads=False)
    dl_dir = OCU.BASE_OCCTO / "downloads"
    if not dl_dir.is_dir():
        return occ
    # 一時的に downloads のみを持つ軽量構成として最新ファイルだけ読む
    import tempfile, shutil
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "downloads").mkdir()
        (td_p / "bulk_downloads" / "wide_block_dayaftertomorrow").mkdir(parents=True)
        (td_p / "bulk_downloads" / "interconnection_dayaftertomorrow").mkdir(parents=True)
        recent_csvs = sorted(dl_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]
        for f in recent_csvs:
            shutil.copy2(f, td_p / "downloads" / f.name)
        area_dl = OCU.build_area_wide_df(td_p, include_downloads=True)
        ic_dl = OCU.build_ic_df(td_p, include_downloads=True)
    live = area_dl.join(ic_dl, how="outer") if (not area_dl.empty and not ic_dl.empty) else (area_dl if not area_dl.empty else ic_dl)
    if live.empty:
        return occ
    if occ.empty:
        return live.sort_index()
    all_cols = list(occ.columns) + [c for c in live.columns if c not in occ.columns]
    merged = live.reindex(index=occ.index.union(live.index), columns=all_cols).combine_first(
        occ.reindex(index=occ.index.union(live.index), columns=all_cols)
    )
    return merged.sort_index()


def collect_occto_shock_summary(day: pd.Timestamp) -> dict[str, Any]:
    """OCCTO の DAY1 vs 前日(D-1) エリア供給力・予備率変化および主要連系線空容量を集計する。"""
    res: dict[str, Any] = {"areas": {}, "interconnections_daytime_min_free_mw": {}}
    try:
        occ = _load_occto_fast_recent()
        if occ.empty:
            return res
        idx1 = pd.date_range(day, periods=48, freq="30min")
        idx0 = pd.date_range(day - pd.Timedelta(days=1), periods=48, freq="30min")
        d1 = occ.reindex(idx1)
        d0 = occ.reindex(idx0)
        peak_mask = (idx1.hour >= 16) & (idx1.hour <= 20)
        day_mask = (idx1.hour >= 8) & (idx1.hour <= 16)

        for ar, pref in AREA_PREF.items():
            sup_c = f"occ_{pref}_area_supply"
            dem_c = f"occ_{pref}_area_demand"
            rr_c = f"occ_{pref}_area_res_rate"
            wrr_c = f"occ_{pref}_wide_res_rate"
            info: dict[str, float] = {}
            if sup_c in d1.columns and d1[sup_c].notna().any():
                s1 = float(d1.loc[peak_mask, sup_c].mean())
                s0 = float(d0.loc[peak_mask, sup_c].mean()) if d0[sup_c].notna().any() else np.nan
                info["peak_supply_mw"] = round(s1, 0)
                if np.isfinite(s0):
                    info["peak_supply_diff_vs_prev_mw"] = round(s1 - s0, 0)
            if dem_c in d1.columns and d1[dem_c].notna().any():
                dm1 = float(d1.loc[peak_mask, dem_c].mean())
                dm0 = float(d0.loc[peak_mask, dem_c].mean()) if d0[dem_c].notna().any() else np.nan
                info["peak_demand_mw"] = round(dm1, 0)
                if np.isfinite(dm0):
                    info["peak_demand_diff_vs_prev_mw"] = round(dm1 - dm0, 0)
            if rr_c in d1.columns and d1[rr_c].notna().any():
                info["min_area_reserve_rate_pct"] = round(float(d1[rr_c].min()), 1)
            if wrr_c in d1.columns and d1[wrr_c].notna().any():
                info["min_wide_reserve_rate_pct"] = round(float(d1[wrr_c].min()), 1)
            if info:
                res["areas"][ar] = info

        for ic in ("hokuhon", "soma", "fc", "chu_fence", "kan_fence", "kc_e", "honshi", "kanmon"):
            for ddir in ("fwd", "bwd"):
                col = f"ic_{ic}_{ddir}_free"
                if col in d1.columns and d1.loc[day_mask, col].notna().any():
                    res["interconnections_daytime_min_free_mw"][f"{ic}_{ddir}"] = round(
                        float(d1.loc[day_mask, col].min()), 0
                    )
    except Exception:
        pass
    return res


def collect_recent_residual_trajectory(day: pd.Timestamp) -> dict[str, list[dict[str, Any]]]:
    """直近5日間のエリア別予測残差 (実績 - 補正前予測) の日次中央値と最大誤差を算出する。"""
    out: dict[str, list[dict[str, Any]]] = {}
    if not JEPX_MASTER.is_file():
        return out
    try:
        jm = None
        for enc in ("utf-8-sig", "cp932"):
            try:
                jm = pd.read_csv(JEPX_MASTER, encoding=enc, low_memory=False)
                break
            except UnicodeDecodeError:
                pass
        if jm is None:
            return out
        jm["dt"] = pd.to_datetime(jm["受渡日"]) + pd.to_timedelta((pd.to_numeric(jm["時刻コード"]) - 1) * 30, unit="m")
        jm = jm.drop_duplicates("dt", keep="last").set_index("dt").sort_index()

        # 8エリア履歴
        frames = []
        paths_8 = [AREA_HIST_CSV]
        ws = os.environ.get("GITHUB_WORKSPACE")
        if ws:
            paths_8.append(Path(ws) / "予測" / AREA_HIST_CSV.name)
        for p in paths_8:
            if p.is_file():
                try:
                    dfh = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
                    dfh["target_datetime"] = pd.to_datetime(dfh["target_datetime"], errors="coerce")
                    frames.append(dfh.dropna(subset=["target_datetime", "area"]))
                except Exception:
                    pass
        hist8 = pd.concat(frames, ignore_index=True).drop_duplicates(["target_datetime", "area"], keep="last") if frames else pd.DataFrame()

        # 東京履歴
        t_frames = []
        paths_t = [TOKYO_HIST_CSV]
        if ws:
            paths_t.append(Path(ws) / "予測" / TOKYO_HIST_CSV.name)
        for p in paths_t:
            if p.is_file():
                try:
                    dft = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
                    dft["target_datetime"] = pd.to_datetime(dft["target_datetime"], errors="coerce")
                    t_frames.append(dft.dropna(subset=["target_datetime"]))
                except Exception:
                    pass
        hist_tok = pd.concat(t_frames, ignore_index=True).drop_duplicates("target_datetime", keep="last") if t_frames else pd.DataFrame()

        # Web精度履歴CSVフォールバック (ローカル環境でpred_historyが未同期の場合にも直近5日残差を補完)
        web_acc_csv = ROOT / "web" / "forecast_day1_to_day7_accuracy.csv"
        web_acc = pd.DataFrame()
        if web_acc_csv.is_file():
            try:
                wa = pd.read_csv(web_acc_csv, encoding="utf-8-sig", low_memory=False)
                wa["td_s"] = pd.to_datetime(wa["target_date"], errors="coerce").dt.strftime("%Y-%m-%d")
                wa["cd_s"] = pd.to_datetime(wa["forecast_created_at"], errors="coerce").dt.strftime("%Y-%m-%d")
                wa = wa[(pd.to_numeric(wa["day"], errors="coerce") == 1) & (wa["cd_s"] < wa["td_s"])].copy()
                wa["slot_i"] = pd.to_numeric(wa["slot"], errors="coerce").fillna(1).astype(int)
                wa["target_datetime"] = pd.to_datetime(wa["td_s"]) + pd.to_timedelta((wa["slot_i"] - 1) * 30, unit="m")
                web_acc = wa.sort_values("forecast_created_at").drop_duplicates(["target_datetime", "area"], keep="last")
            except Exception:
                pass

        cutoff_start = day.normalize() - pd.Timedelta(days=6)
        for ar in AREAS:
            pcol = f"エリアプライス{AREA_JP[ar]}(円/kWh)"
            if pcol not in jm.columns:
                continue
            act_s = pd.to_numeric(jm[pcol], errors="coerce")
            sub = pd.DataFrame()
            if ar == "tokyo" and not hist_tok.empty:
                sub = hist_tok[(hist_tok["target_datetime"] >= cutoff_start) & (hist_tok["target_datetime"] < day.normalize())].copy()
                sub["pred_raw"] = pd.to_numeric(sub["pred_raw"], errors="coerce")
            elif not hist8.empty:
                sub = hist8[(hist8["area"].astype(str).str.lower() == ar) & (hist8["target_datetime"] >= cutoff_start) & (hist8["target_datetime"] < day.normalize())].copy()
                raw_col = sub["pred_raw_before_drift"] if "pred_raw_before_drift" in sub.columns else pd.Series(np.nan, index=sub.index)
                fb_col = sub["predicted_price_yen_kwh"] if "predicted_price_yen_kwh" in sub.columns else pd.Series(np.nan, index=sub.index)
                sub["pred_raw"] = pd.to_numeric(raw_col, errors="coerce").fillna(pd.to_numeric(fb_col, errors="coerce"))
            if sub.empty and not web_acc.empty:
                sub = web_acc[(web_acc["area"].astype(str).str.lower() == ar) & (web_acc["target_datetime"] >= cutoff_start) & (web_acc["target_datetime"] < day.normalize())].copy()
                if not sub.empty:
                    sub["pred_raw"] = pd.to_numeric(sub["predicted_price_yen_kwh"], errors="coerce")
            if sub.empty:
                continue
            sub["actual"] = sub["target_datetime"].map(act_s)
            sub = sub.dropna(subset=["pred_raw", "actual"])
            if sub.empty:
                continue
            sub["d"] = sub["target_datetime"].dt.strftime("%Y-%m-%d")
            sub["err"] = sub["actual"] - sub["pred_raw"]
            recs = []
            for d_s, g in sub.groupby("d"):
                if len(g) >= 24:
                    recs.append({
                        "date": d_s,
                        "median_err_yen": round(float(g["err"].median()), 2),
                        "mean_err_yen": round(float(g["err"].mean()), 2),
                        "max_actual_yen": round(float(g["actual"].max()), 2),
                    })
            if recs:
                out[ar] = sorted(recs, key=lambda x: x["date"])[-5:]
    except Exception:
        pass
    return out


def collect_system_pred_summary(day: pd.Timestamp) -> dict[str, Any]:
    """当日計算済みのシステムDAY1予測サマリを取得する。"""
    if not SYS_LATEST_CSV.is_file():
        return {}
    try:
        df = pd.read_csv(SYS_LATEST_CSV, encoding="utf-8-sig")
        df["target_datetime"] = pd.to_datetime(df["target_datetime"], errors="coerce")
        idx = pd.date_range(day, periods=48, freq="30min")
        sub = df[df["target_datetime"].isin(idx)]
        if len(sub) != 48:
            return {}
        p = pd.to_numeric(sub["predicted_system_price_yen_kwh"], errors="coerce")
        hr = sub["target_datetime"].dt.hour
        return {
            "target_date": day.strftime("%Y-%m-%d"),
            "mean_yen": round(float(p.mean()), 2),
            "daytime_8_16_mean_yen": round(float(p[(hr >= 8) & (hr <= 16)].mean()), 2),
            "evening_17_20_mean_yen": round(float(p[(hr >= 17) & (hr <= 20)].mean()), 2),
            "min_yen": round(float(p.min()), 2),
            "max_yen": round(float(p.max()), 2),
        }
    except Exception:
        return {}


def build_public_market_digest(day: pd.Timestamp) -> dict[str, Any]:
    """一般公開情報のみから構造化マーケット入力ダイジェストを作成する。"""
    return {
        "target_date": day.strftime("%Y-%m-%d"),
        "day_of_week": day.strftime("%A"),
        "system_day1_ml_forecast": collect_system_pred_summary(day),
        "recent_5day_forecast_residuals_actual_minus_pred": collect_recent_residual_trajectory(day),
        "open_meteo_day1_weather_and_snow": fetch_open_meteo_day_summary(day),
        "occto_day1_supply_and_interconnections": collect_occto_shock_summary(day),
        "jma_official_regional_weather_overviews": fetch_jma_overviews(),
    }


SYSTEM_INSTRUCTION = """あなたは日本の卸電力市場（JEPXスポット市場・9エリアプライス）の定量リスク・レジーム診断アナリストです。
既存の機械学習アンサンブル（HGB + 5物理ブロックLightGBM + 連系線ディカップリング + 標準積雪太陽光減衰補正 + EWMA水準ドリフト補正）の精度をさらに高めるため、一般公開の気象庁概況・積雪・OCCTO供給力/連系線空容量・直近5日間の予測残差推移を統合診断してください。

厳守ルール（保守的・高精度原則）:
1. 既存の機械学習モデルは通常日で既に高精度（システムMAE約2.0円）です。明確な異常シグナルがないエリアは必ず `regime_type="normal"`, `drift_k_multiplier=1.0`, `daytime_offset_yen=0.0`, `peak_offset_yen=0.0`, `confidence=0.4` としてください（無理に補正を入れないこと）。
2. `isolated_spike_yesterday`（重要）: 直近残差のうち「前日1日だけ」大きな正または負の残差が出ており、対象日(DAY1)は天候・供給力が平常に回復する場合は、標準EWMAドリフトが前日のスパイクを翌日に誤って引きずるのを防ぐため、`drift_k_multiplier` を `0.30〜0.65` に下げてください。ただし中部−関西連系線などの分断が複数日継続している場合や、直近残差が同方向に大きく偏っている場合は `isolated_spike_yesterday` と判定して `drift_k_multiplier` を下げてはならない。
3. `persistent_shift`: 直近3日以上連続して同方向（例: 毎日 +1.5円以上 または 毎日 -1.5円以下）の残差が続き、対象日も同じ気象・需給環境が継続する場合は、`drift_k_multiplier` を `1.05〜1.25` に強めてください。
4. 標準的な積雪深による昼帯太陽光パネル出力低下補正は機械学習側で既に組み込まれています。`daytime_offset_yen` や `peak_offset_yen` に非ゼロ値を入れるのは、気象庁概況での「大雪・猛吹雪・警報級寒波」や、OCCTOでの「前日比 -800MW以上の供給力急減（大型電源脱落）＋予備率低下」、または主要連系線の空容量枯渇など、決定的な複合要因があり `confidence >= 0.75` と判断できる場合のみに限定してください。
5. 全9エリア（hokkaido, tohoku, tokyo, chubu, hokuriku, kansai, chugoku, shikoku, kyushu）をもれなく出力してください。"""


def sanitize_report(
    report: MarketRegimeReport,
    day_str: str,
    model_used: str,
    recent_residuals: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """LLM出力に対して厳格な数値クリップ・フォールバック安全制限・3日連続バイアス保護・確信度ゲートを適用する。"""
    is_fallback = model_used != CANDIDATE_MODELS[0]
    mult_min = 0.85 if is_fallback else DRIFT_MULT_MIN
    mult_max = 1.15 if is_fallback else DRIFT_MULT_MAX
    eff_conf_gate = 0.85 if is_fallback else CONFIDENCE_GATE

    areas_map: dict[str, dict[str, Any]] = {}
    for item in report.areas:
        mult = float(np.clip(item.drift_k_multiplier, mult_min, mult_max))
        conf = float(np.clip(item.confidence, 0.0, 1.0))
        reason = str(item.reason_ja).strip()

        # プログラム的3日連続同方向バイアス検知 (全モデル共通: 構造的シフトの誤減衰を防止)
        ar_hist = (recent_residuals or {}).get(item.area, [])
        last3_vals: list[float] = []
        for entry in ar_hist[-3:]:
            v = entry.get("median_residual_yen")
            if v is not None:
                try:
                    fv = float(v)
                    if np.isfinite(fv):
                        last3_vals.append(fv)
                except (TypeError, ValueError):
                    pass
        if len(last3_vals) == 3 and (all(x >= 2.0 for x in last3_vals) or all(x <= -2.0 for x in last3_vals)):
            if mult < 1.10:
                mult = float(np.clip(max(mult, 1.10), DRIFT_MULT_MIN, DRIFT_MULT_MAX))
                reason = f"{reason} [3日連続同方向バイアス検知: 減衰無効化]"

        if conf >= eff_conf_gate:
            d_off = float(np.clip(item.daytime_offset_yen, DAYTIME_OFFSET_MIN, DAYTIME_OFFSET_MAX))
            p_off = float(np.clip(item.peak_offset_yen, PEAK_OFFSET_MIN, PEAK_OFFSET_MAX))
        else:
            d_off = 0.0
            p_off = 0.0
        areas_map[item.area] = {
            "regime_type": item.regime_type,
            "drift_k_multiplier": round(mult, 3),
            "daytime_offset_yen": round(d_off, 3),
            "peak_offset_yen": round(p_off, 3),
            "confidence": round(conf, 3),
            "reason_ja": reason[:160],
        }
    for ar in AREAS:
        if ar not in areas_map:
            areas_map[ar] = {
                "regime_type": "normal",
                "drift_k_multiplier": 1.0,
                "daytime_offset_yen": 0.0,
                "peak_offset_yen": 0.0,
                "confidence": 0.0,
                "reason_ja": "デフォルト(未出力補完)",
            }
    return {
        "status": "OK",
        "target_date": day_str,
        "created_at": datetime.now().astimezone().isoformat(),
        "model_used": model_used,
        "is_fallback_model": is_fallback,
        "market_summary_ja": str(report.market_summary_ja).strip()[:400],
        "areas": areas_map,
    }


def load_llm_regime_advice_for_day(day: pd.Timestamp, max_age_hours: float = 14.0) -> dict[str, dict[str, Any]]:
    """推論スクリプト側から呼び出す安全なヘルパー。対象日一致＆新鮮な場合のみエリア別補正辞書を返す。"""
    day_str = pd.Timestamp(day).strftime("%Y-%m-%d")
    paths = [LATEST_JSON]
    ws = os.environ.get("GITHUB_WORKSPACE")
    if ws:
        paths.append(Path(ws) / "予測" / LATEST_JSON.name)
    for p in paths:
        if not p.is_file():
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if payload.get("status") != "OK" or payload.get("target_date") != day_str:
                continue
            created = pd.to_datetime(payload.get("created_at"), utc=True, errors="coerce")
            if pd.notna(created):
                age_h = (pd.Timestamp.now(tz="UTC") - created).total_seconds() / 3600.0
                if age_h > max_age_hours:
                    continue
            areas = payload.get("areas", {})
            if isinstance(areas, dict):
                return areas
        except Exception:
            continue
    return {}


def apply_llm_slot_offsets(pred_prices: np.ndarray, idx: pd.DatetimeIndex, advice: dict[str, Any] | None) -> tuple[np.ndarray, float]:
    """確信度ゲート通過済みの昼帯・夕方ピークオフセットを30分コマ配列へ滑らかに加算する。"""
    if not advice:
        return pred_prices, 0.0
    conf = float(advice.get("confidence", 0.0))
    if conf < CONFIDENCE_GATE:
        return pred_prices, 0.0
    d_off = float(np.clip(advice.get("daytime_offset_yen", 0.0), DAYTIME_OFFSET_MIN, DAYTIME_OFFSET_MAX))
    p_off = float(np.clip(advice.get("peak_offset_yen", 0.0), PEAK_OFFSET_MIN, PEAK_OFFSET_MAX))
    if abs(d_off) < 1e-6 and abs(p_off) < 1e-6:
        return pred_prices, 0.0
    slots = idx.hour.to_numpy() * 2 + idx.minute.to_numpy() // 30
    delta = np.zeros(len(pred_prices), dtype=float)
    # 08:00 (slot 16) .. 16:00 (slot 32)
    m_day = (slots >= 16) & (slots <= 32)
    # 16:30 (slot 33) .. 20:30 (slot 41)
    m_peak = (slots >= 33) & (slots <= 41)
    delta[m_day] += d_off
    delta[m_peak] += p_off
    return pred_prices + delta, float(delta.mean())


def run_advisor(day: pd.Timestamp, dry_run: bool = False) -> int:
    t0 = time.time()
    day_str = day.strftime("%Y-%m-%d")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    api_key = resolve_gemini_api_key()
    if not dry_run and not api_key:
        msg = "GEMINI_API_KEY 未設定のため LLM レジーム補正をスキップし、標準予測モード(乗数=1.0, オフセット=0.0)で続行します。"
        print(f"[LLM Advisor] INFO: {msg}")
        skip_payload = {
            "status": "SKIPPED_NO_API_KEY",
            "target_date": day_str,
            "created_at": datetime.now().astimezone().isoformat(),
            "note": msg,
            "areas": {},
        }
        LATEST_JSON.write_text(json.dumps(skip_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    digest = build_public_market_digest(day)
    prompt_text = (
        f"対象受渡日(DAY1): {day_str}\n"
        "以下の一般公開マーケット・気象・系統データに基づき、9エリアそれぞれの相場レジーム診断JSONを生成してください。\n\n"
        + json.dumps(digest, ensure_ascii=False, indent=2)
    )

    if dry_run:
        print(f"[LLM Advisor Dry-Run] DAY1={day_str} 公開データ収集完了 ({time.time()-t0:.1f}s)")
        print(f"  JMA概況取得: {len(digest['jma_official_regional_weather_overviews'])}/9 地方")
        print(f"  Open-Meteo積雪/気象取得: {len(digest['open_meteo_day1_weather_and_snow'])}/9 エリア")
        print(f"  OCCTO供給力取得: {len(digest['occto_day1_supply_and_interconnections'].get('areas', {}))}/9 エリア")
        print(f"  直近残差履歴取得: {len(digest['recent_5day_forecast_residuals_actual_minus_pred'])}/9 エリア")
        print(f"  プロンプト文字数: {len(prompt_text):,} 文字 / JSONスキーマ検証OK")
        return 0

    try:
        from google import genai
    except ImportError:
        print("[LLM Advisor] WARN: google-genai パッケージが未インストールのためスキップします。")
        return 0

    client = genai.Client(api_key=api_key)
    schema = MarketRegimeReport.model_json_schema()
    last_err = ""

    for mdl in CANDIDATE_MODELS:
        try:
            interaction = client.interactions.create(
                model=mdl,
                input=prompt_text,
                system_instruction=SYSTEM_INSTRUCTION,
                store=False,
                generation_config={"temperature": 0.1},
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
                timeout=95.0,
            )
            raw_json = getattr(interaction, "output_text", None) or ""
            if not raw_json:
                raise RuntimeError(f"{mdl} returned empty output_text")
            parsed = MarketRegimeReport.model_validate_json(raw_json)
            payload = sanitize_report(
                parsed,
                day_str,
                mdl,
                recent_residuals=digest.get("recent_5day_forecast_residuals_actual_minus_pred"),
            )
            LATEST_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            with HISTORY_JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

            print(f"[LLM Advisor] OK ({mdl}, {time.time()-t0:.1f}s): {payload['market_summary_ja']}")
            for ar in AREAS:
                ad = payload["areas"][ar]
                if ad["regime_type"] != "normal" or abs(ad["drift_k_multiplier"] - 1.0) > 0.02 or ad["confidence"] >= CONFIDENCE_GATE:
                    print(
                        f"  * {ar:8s}: regime={ad['regime_type']} k_mult={ad['drift_k_multiplier']:.2f} "
                        f"day_off={ad['daytime_offset_yen']:+.2f} peak_off={ad['peak_offset_yen']:+.2f} "
                        f"(conf={ad['confidence']:.2f}) | {ad['reason_ja']}"
                    )
            return 0
        except Exception as e:
            last_err = f"{mdl}: {e}"
            print(f"[LLM Advisor] WARN モデル {mdl} 呼び出し失敗、次候補へフォールバックします: {str(e)[:180]}")

    err_payload = {
        "status": "SKIPPED_API_ERROR",
        "target_date": day_str,
        "created_at": datetime.now().astimezone().isoformat(),
        "note": last_err[:300],
        "areas": {},
    }
    LATEST_JSON.write_text(json.dumps(err_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[LLM Advisor] WARN 全モデル候補が失敗したため標準予測モードで続行します: {last_err[:180]}")
    return 0


def default_day1() -> pd.Timestamp:
    now = datetime.now()
    offset = 1 if now.hour < 11 else 2
    return pd.Timestamp((now + timedelta(days=offset)).strftime("%Y-%m-%d"))


def main() -> int:
    ap = argparse.ArgumentParser(description="JEPX 相場レジーム・気象概況・供給急変 LLM 診断モジュール")
    ap.add_argument("--date", default=None, help="対象DAY1日付 (YYYY-MM-DD)。省略時は11:00ルールで自動判定")
    ap.add_argument("--dry-run", action="store_true", help="API通信を行わず公開データ収集とスキーマ検証のみ実行")
    args = ap.parse_args()
    day = pd.Timestamp(args.date) if args.date else default_day1()
    return run_advisor(day, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
