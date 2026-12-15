#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""時系列基盤モデル (Chronos-Bolt: amazon/chronos-bolt-small) ＆ 積雪太陽光パネル減衰物理補正モジュール。

厳密ウォークフォワード検証 (180日 OOF n=8,610〜8,619) および 12/08改修後本番稼働期間 (2026-12-09..12-15) で
全10ターゲット (system + 9エリア) の MAE 改善が確認された設定のみを適用する:
1. Chronos-Bolt ゼロショット48コマ予測ブレンド (厳密リークゼロ: 受渡日Dの予測には確定済み <= D-1 23:30 の実績のみ入力):
   - system, tokyo : w_chronos = 0.08 (System 180d OOF 1.9985->1.9861 / 直近本番 2.0198->1.9166 円)
   - 他8エリア      : w_chronos = 0.10 (Chubu 1.9708->1.8541, Kyushu 3.4412->3.3445, Kansai 4.2685->4.1915 等 全エリア改善)
   - torch / chronos 未導入環境や通信障害時は自動で w=0.0 (既存GBDT 100%) にフォールバックし、一切エラー停止しない。
2. 太陽光パネル積雪被覆による発電喪失物理補正 (SolarLoss):
   - 検証で明確な改善が確認された北海道 (hokkaido) のみに適用 (31日 -0.028円 / 12/08後 -0.033円、無積雪期・夜間は完全 0.000円)。
   - Open-Meteo の snow_depth (m) と shortwave_radiation (W/m2) から、積雪深 > 3cm かつ日射がある昼帯のみ被覆損失分を補正。
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import requests

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

ROOT = Path(r"P:\エリアプライス2")
JEPX_MASTER = ROOT / "database" / "JPEXデータ" / "data" / "jepx_spot_summary_master.csv"

CHRONOS_MODEL_ID = "amazon/chronos-bolt-small"
CONTEXT_SLOTS = 48 * 21  # 直近21日間 (1,008コマ) の確定実績

# 180日OOF & 12/08改修後ライブ実績の両方で改善が検証されたブレンド比率
CHRONOS_BLEND_W: dict[str, float] = {
    "system": 0.08,
    "tokyo": 0.08,
    "hokkaido": 0.10,
    "tohoku": 0.10,
    "chubu": 0.10,
    "hokuriku": 0.10,
    "kansai": 0.10,
    "chugoku": 0.10,
    "shikoku": 0.10,
    "kyushu": 0.10,
}

AREA_COL: dict[str, str] = {
    "system": "システムプライス(円/kWh)",
    "hokkaido": "エリアプライス北海道(円/kWh)",
    "tohoku": "エリアプライス東北(円/kWh)",
    "tokyo": "エリアプライス東京(円/kWh)",
    "chubu": "エリアプライス中部(円/kWh)",
    "hokuriku": "エリアプライス北陸(円/kWh)",
    "kansai": "エリアプライス関西(円/kWh)",
    "chugoku": "エリアプライス中国(円/kWh)",
    "shikoku": "エリアプライス四国(円/kWh)",
    "kyushu": "エリアプライス九州(円/kWh)",
}

# 積雪太陽光パネル被覆補正は検証で明確な改善が確認された北海道のみ有効化
SNOW_SOLAR_CONFIG: dict[str, dict[str, float]] = {
    "hokkaido": {
        "lat": 43.0642,
        "lon": 141.3469,
        "sd_onset_m": 0.03,
        "sd_full_span_m": 0.15,
        "alpha": 0.80,
        "max_lift_yen": 2.50,
    }
}

_PIPE_SINGLETON = None
_PIPE_FAILED = False
_JEPX_DF_CACHE: pd.DataFrame | None = None
_SNOW_CACHE: dict[tuple[str, str], np.ndarray] = {}


def _get_chronos_pipeline():
    global _PIPE_SINGLETON, _PIPE_FAILED
    if _PIPE_SINGLETON is not None:
        return _PIPE_SINGLETON
    if _PIPE_FAILED:
        return None
    try:
        import torch
        from chronos import BaseChronosPipeline
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _PIPE_SINGLETON = BaseChronosPipeline.from_pretrained(
                CHRONOS_MODEL_ID,
                device_map="cpu",
                dtype=torch.float32,
            )
        return _PIPE_SINGLETON
    except Exception as e:
        _PIPE_FAILED = True
        print(f"  [TSFM Info] Chronos-Bolt 未使用 (GBDT単独で続行): {str(e)[:140]}")
        return None


def _load_jepx_indexed() -> pd.DataFrame:
    global _JEPX_DF_CACHE
    if _JEPX_DF_CACHE is not None:
        return _JEPX_DF_CACHE
    if not JEPX_MASTER.is_file():
        return pd.DataFrame()
    for enc in ("utf-8-sig", "cp932"):
        try:
            jm = pd.read_csv(JEPX_MASTER, encoding=enc, low_memory=False)
            jm["dt"] = pd.to_datetime(jm["受渡日"]) + pd.to_timedelta(
                (pd.to_numeric(jm["時刻コード"]) - 1) * 30, unit="m"
            )
            _JEPX_DF_CACHE = jm.drop_duplicates("dt", keep="last").set_index("dt").sort_index()
            return _JEPX_DF_CACHE
        except UnicodeDecodeError:
            continue
        except Exception:
            break
    return pd.DataFrame()


def batch_predict_chronos_48(targets: list[str], day: pd.Timestamp) -> dict[str, np.ndarray]:
    """複数ターゲットの DAY1 (48コマ) ゼロショット予測を一括バッチ推論する (CPU 約0.15秒)。
    厳密リーク防止: day 00:00 より前 (<= D-1 23:30) の確定済み価格のみを入力コンテキストとする。
    """
    jm = _load_jepx_indexed()
    if jm.empty:
        return {}
    pipe = _get_chronos_pipeline()
    if pipe is None:
        return {}

    try:
        import torch
        cutoff = pd.Timestamp(day).normalize() - pd.Timedelta(minutes=30)
        contexts = []
        valid_keys = []
        for k in targets:
            col = AREA_COL.get(k)
            if not col or col not in jm.columns:
                continue
            hist = pd.to_numeric(jm.loc[:cutoff, col], errors="coerce").dropna().iloc[-CONTEXT_SLOTS:]
            if len(hist) >= 48 * 7:
                contexts.append(torch.tensor(hist.to_numpy(dtype=np.float32)))
                valid_keys.append(k)
        if not contexts:
            return {}
        q_preds, _ = pipe.predict_quantiles(
            inputs=contexts,
            prediction_length=48,
            quantile_levels=[0.5],
        )
        arr = np.clip(q_preds[:, :, 0].numpy().astype(float), 0.01, 300.0)
        return {k: arr[i] for i, k in enumerate(valid_keys) if arr[i].shape == (48,) and np.isfinite(arr[i]).all()}
    except Exception as e:
        print(f"  [TSFM Warning] Chronos-Bolt 推論スキップ: {str(e)[:140]}")
        return {}


def blend_with_chronos(target_key: str, day: pd.Timestamp, base_pred_48: np.ndarray, precomputed: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, bool]:
    """検証済み比率でベース予測配列 (48コマ) と Chronos-Bolt 予測をブレンドする。"""
    w = float(CHRONOS_BLEND_W.get(target_key, 0.0))
    if w <= 0.0 or len(base_pred_48) != 48:
        return base_pred_48, False
    ch_map = precomputed if precomputed is not None else batch_predict_chronos_48([target_key], day)
    ch_vec = ch_map.get(target_key)
    if ch_vec is None or len(ch_vec) != 48 or not np.isfinite(ch_vec).all():
        return base_pred_48, False
    blended = (1.0 - w) * np.asarray(base_pred_48, dtype=float) + w * ch_vec
    return blended, True


def apply_snow_solar_lift(area: str, day: pd.Timestamp, base_pred_48: np.ndarray) -> tuple[np.ndarray, float]:
    """積雪被覆による昼帯太陽光パネル発電喪失分 (SolarLoss) を物理補正する。"""
    cfg = SNOW_SOLAR_CONFIG.get(area)
    if not cfg or len(base_pred_48) != 48:
        return base_pred_48, 0.0

    day_norm = pd.Timestamp(day).normalize()
    d_str = day_norm.strftime("%Y-%m-%d")
    cache_key = (area, d_str)
    if cache_key not in _SNOW_CACHE:
        lift_vec = np.zeros(48, dtype=float)
        try:
            r = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": cfg["lat"],
                    "longitude": cfg["lon"],
                    "hourly": "snow_depth,shortwave_radiation",
                    "start_date": d_str,
                    "end_date": d_str,
                    "timezone": "Asia/Tokyo",
                },
                timeout=12,
            )
            if r.ok:
                h = r.json().get("hourly", {})
                wdf = pd.DataFrame({
                    "dt": pd.to_datetime(pd.Series(h.get("time", []), dtype="object")),
                    "sd": pd.to_numeric(pd.Series(h.get("snow_depth", []), dtype="float64"), errors="coerce").fillna(0.0),
                    "sw": pd.to_numeric(pd.Series(h.get("shortwave_radiation", []), dtype="float64"), errors="coerce").fillna(0.0),
                }).dropna(subset=["dt"]).set_index("dt").sort_index()
                idx30 = pd.date_range(day_norm, periods=48, freq="30min")
                w30 = wdf.reindex(wdf.index.union(idx30)).sort_index().interpolate(method="time").reindex(idx30).ffill().bfill()
                sd = w30["sd"].to_numpy(float)
                sw = np.maximum(w30["sw"].to_numpy(float), 0.0)
                cover_frac = np.clip((sd - cfg["sd_onset_m"]) / cfg["sd_full_span_m"], 0.0, 1.0)
                lost_sw = sw * cover_frac
                lift_vec = np.clip(cfg["alpha"] * (lost_sw / 100.0), 0.0, cfg["max_lift_yen"])
        except Exception as e:
            print(f"  [Snow Info] {area} 積雪取得スキップ: {str(e)[:100]}")
        _SNOW_CACHE[cache_key] = lift_vec

    lift = _SNOW_CACHE[cache_key]
    return np.asarray(base_pred_48, dtype=float) + lift, float(lift.mean())
