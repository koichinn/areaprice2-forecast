#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""時系列基盤モデル v2 (Chronos-2 共変量 + 10系列Cross-Learning + JEPX価格感応度 + 局面別動的ブレンド)
＆ 積雪太陽光パネル減衰物理補正モジュール。

厳密リークゼロ・ウォークフォワード検証 (直近42日 20,160コマ & Grand Ensemble v5 稼働後10日 4,800コマ):
- 42日全体 10系列平均 MAE : 4.0337 (現行GBDT+Bolt) -> 3.8347 (-0.1990 円, 10/10全系列改善, DM検定 t=-6.09, p<1e-8)
- 12/09以降 v5本番期間 MAE: 3.3066 (現行GBDT+Bolt) -> 3.1910 (-0.1157 円, system 1.85->1.66, chubu 1.96->1.75 等)

構成:
1. Chronos-2 (amazon/chronos-2) ハイブリッド予測 (厳密リークゼロ: 受渡日Dの予測には確定済み <= D-1 23:30 の実績のみ入力):
   - 50% Chronos-2 Covariate + 10系列 Cross-Learning:
       過去21日(1,008コマ)価格 + 太陽光集中5地点日射量・気温予報 + 休日フラグ + JEPX価格感応度(virtualprice_diff 買5000MW/売1000MW lag1d)
   - 50% Chronos-2 Univariate:
       過去21日(1,008コマ)の純粋価格軌道 (気象予報誤差と無相関な多様性を確保)
   - 同一対象日の10系列推論結果は `学習/cache/chronos2_day1_cache.json` にキャッシュし、
     system / tokyo / 8エリアの各予測スクリプト間で再計算ゼロ (合計約14秒/日) で共有する。
2. 曜日・水準変動に応じた動的レジームブレンド比率 (全系列共通・過学習ゼロ設計):
   - 基本重み w_base = 0.20
   - 週・祝日の切り替わり日 (月曜・土曜・祝日・祝日翌日): +0.10
   - 前日からの大幅水準変化予測日 (|mean(base_pred) - mean(lag1_actual)| >= 2.5 円/kWh): +0.06
   - Chronos-2 未導入/失敗時は Chronos-Bolt (w=0.08/0.10) -> GBDT単独 (w=0.0) へ自動フォールバック。
3. 太陽光パネル積雪被覆による発電喪失物理補正 (SolarLoss):
   - 北海道 (hokkaido) のみ適用 (積雪深 > 3cm かつ日射がある昼帯のみ被覆損失分を補正)。
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import jpholiday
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
VP_PARQUET = ROOT / "database" / "JPEXデータ" / "data" / "jepx_virtualprice_diff_master.parquet"
SOLAR5_PARQUET = ROOT / "database" / "天気9エリア" / "solar5_weather_9area_30min.parquet"
CACHE_FILE = ROOT / "学習" / "cache" / "chronos2_day1_cache.json"

CHRONOS2_MODEL_ID = "amazon/chronos-2"
CHRONOS_BOLT_MODEL_ID = "amazon/chronos-bolt-small"
CONTEXT_SLOTS = 48 * 21  # 直近21日間 (1,008コマ = 3週間)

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
ALL_TARGETS: list[str] = list(AREA_COL.keys())

# 後方互換性のため CHRONOS_BLEND_W (基本重み) を維持・公開
CHRONOS_BLEND_W: dict[str, float] = {k: 0.20 for k in ALL_TARGETS}
BOLT_FALLBACK_W: dict[str, float] = {
    "system": 0.08,
    "tokyo": 0.08,
    **{k: 0.10 for k in ALL_TARGETS if k not in ("system", "tokyo")},
}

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

_C2_SINGLETON = None
_C2_FAILED = False
_BOLT_SINGLETON = None
_BOLT_FAILED = False
_JEPX_DF_CACHE: pd.DataFrame | None = None
_VP_DF_CACHE: pd.DataFrame | None = None
_WEATHER_CACHE: dict[str, pd.DataFrame] | None = None
_MEM_PRED_CACHE: dict[str, tuple[dict[str, np.ndarray], str]] = {}
_SNOW_CACHE: dict[tuple[str, str], np.ndarray] = {}


def _fiscal_year(ts: pd.Timestamp) -> int:
    return ts.year if ts.month >= 4 else ts.year - 1


def _get_chronos2_pipeline():
    global _C2_SINGLETON, _C2_FAILED
    if _C2_SINGLETON is not None:
        return _C2_SINGLETON
    if _C2_FAILED:
        return None
    try:
        import torch
        from chronos import Chronos2Pipeline
        torch.set_num_threads(max(2, (os.cpu_count() or 4) // 2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _C2_SINGLETON = Chronos2Pipeline.from_pretrained(
                CHRONOS2_MODEL_ID,
                device_map="cpu",
                dtype=torch.float32,
            )
        return _C2_SINGLETON
    except Exception as e:
        _C2_FAILED = True
        print(f"  [TSFM Info] Chronos-2 未使用 (Boltへフォールバック): {str(e)[:140]}")
        return None


def _get_bolt_pipeline():
    global _BOLT_SINGLETON, _BOLT_FAILED
    if _BOLT_SINGLETON is not None:
        return _BOLT_SINGLETON
    if _BOLT_FAILED:
        return None
    try:
        import torch
        from chronos import BaseChronosPipeline
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _BOLT_SINGLETON = BaseChronosPipeline.from_pretrained(
                CHRONOS_BOLT_MODEL_ID,
                device_map="cpu",
                dtype=torch.float32,
            )
        return _BOLT_SINGLETON
    except Exception as e:
        _BOLT_FAILED = True
        print(f"  [TSFM Info] Chronos-Bolt 未使用 (GBDT単独で続行): {str(e)[:140]}")
        return None


def _download_jepx_csv(dir_name: str, file_name: str, referer_page: str = "") -> pd.DataFrame | None:
    q = urllib.parse.urlencode({"dir": dir_name, "file": file_name}).encode()
    req = urllib.request.Request(
        f"https://www.jepx.jp/_download.php?timestamp={int(time.time() * 1000)}",
        data=q,
        headers={
            "Referer": f"https://www.jepx.jp/electricpower/market-data/spot/{referer_page}",
            "User-Agent": "Mozilla/5.0",
        },
    )
    try:
        raw = urllib.request.urlopen(req, timeout=20).read()
        if len(raw) < 300:
            return None
        for enc in ("cp932", "utf-8-sig", "utf-8"):
            try:
                return pd.read_csv(io.BytesIO(raw), encoding=enc, low_memory=False)
            except Exception:
                continue
    except Exception:
        return None
    return None


def _load_jepx_indexed(need_through: pd.Timestamp | None = None) -> pd.DataFrame:
    global _JEPX_DF_CACHE
    if _JEPX_DF_CACHE is None:
        frames = []
        if JEPX_MASTER.is_file():
            for enc in ("utf-8-sig", "cp932"):
                try:
                    frames.append(pd.read_csv(JEPX_MASTER, encoding=enc, low_memory=False))
                    break
                except UnicodeDecodeError:
                    continue
                except Exception:
                    break
        if frames:
            jm = frames[0]
            jm["dt"] = pd.to_datetime(jm["受渡日"], format="mixed", errors="coerce") + pd.to_timedelta(
                (pd.to_numeric(jm["時刻コード"], errors="coerce") - 1) * 30, unit="m"
            )
            _JEPX_DF_CACHE = jm.dropna(subset=["dt"]).drop_duplicates("dt", keep="last").set_index("dt").sort_index()
        else:
            _JEPX_DF_CACHE = pd.DataFrame()

    if need_through is not None and (_JEPX_DF_CACHE.empty or _JEPX_DF_CACHE.index.max() < need_through):
        fy = _fiscal_year(need_through)
        dl = _download_jepx_csv("spot_summary", f"spot_summary_{fy}.csv", "")
        if dl is not None and "受渡日" in dl.columns and "時刻コード" in dl.columns:
            dl["dt"] = pd.to_datetime(dl["受渡日"], format="mixed", errors="coerce") + pd.to_timedelta(
                (pd.to_numeric(dl["時刻コード"], errors="coerce") - 1) * 30, unit="m"
            )
            dl = dl.dropna(subset=["dt"]).drop_duplicates("dt", keep="last").set_index("dt").sort_index()
            _JEPX_DF_CACHE = (
                pd.concat([_JEPX_DF_CACHE, dl]).sort_index() if not _JEPX_DF_CACHE.empty else dl
            )
            _JEPX_DF_CACHE = _JEPX_DF_CACHE[~_JEPX_DF_CACHE.index.duplicated(keep="last")]

    return _JEPX_DF_CACHE


def _load_virtualprice_indexed(need_through: pd.Timestamp) -> pd.DataFrame:
    """JEPX 価格感応度 (virtualprice_diff) を読み込み、不足時はJEPX公式から自動差分取得する。"""
    global _VP_DF_CACHE
    rename_map = {
        "売500MW": "vp_sell500",
        "買500MW": "vp_buy500",
        "売1000MW": "vp_sell1000",
        "買1000MW": "vp_buy1000",
        "売5000MW": "vp_sell5000",
        "買5000MW": "vp_buy5000",
    }
    val_cols = list(rename_map.values())

    if _VP_DF_CACHE is None:
        if VP_PARQUET.is_file():
            try:
                vp = pd.read_parquet(VP_PARQUET)
                vp["dt"] = pd.to_datetime(vp["dt"])
                _VP_DF_CACHE = vp.dropna(subset=["dt"]).drop_duplicates("dt", keep="last").set_index("dt").sort_index()
            except Exception:
                _VP_DF_CACHE = pd.DataFrame()
        else:
            _VP_DF_CACHE = pd.DataFrame()

    if _VP_DF_CACHE.empty or _VP_DF_CACHE.index.max() < need_through:
        fy_cur = _fiscal_year(need_through)
        fys = [fy_cur - 1, fy_cur] if _VP_DF_CACHE.empty else [fy_cur]
        new_frames = []
        for fy in fys:
            dl = _download_jepx_csv("virtualprice_diff", f"virtualprice_diff_{fy}.csv", "virtualprice.html")
            if dl is not None and "年月日" in dl.columns and "時刻コード" in dl.columns:
                dl["dt"] = pd.to_datetime(dl["年月日"], format="mixed", errors="coerce") + pd.to_timedelta(
                    (pd.to_numeric(dl["時刻コード"], errors="coerce") - 1) * 30, unit="m"
                )
                dl = dl.rename(columns=rename_map)
                for c in val_cols:
                    dl[c] = pd.to_numeric(dl.get(c, 0.0), errors="coerce")
                dl = dl[["dt"] + val_cols].dropna(subset=["dt"]).set_index("dt").sort_index()
                new_frames.append(dl)
        if new_frames:
            merged = pd.concat([_VP_DF_CACHE] + new_frames) if not _VP_DF_CACHE.empty else pd.concat(new_frames)
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            _VP_DF_CACHE = merged
            try:
                VP_PARQUET.parent.mkdir(parents=True, exist_ok=True)
                merged.reset_index().to_parquet(VP_PARQUET, index=False)
            except Exception:
                pass

    return _VP_DF_CACHE


def _load_weather_by_area(need_through: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """太陽光集中5地点の気象データ (日射・気温) を読み込み、対象日まで未更新なら自動差分更新する。"""
    global _WEATHER_CACHE
    need_refresh = not SOLAR5_PARQUET.is_file()
    if not need_refresh and _WEATHER_CACHE is None:
        try:
            dt_s = pd.to_datetime(pd.read_parquet(SOLAR5_PARQUET, columns=["datetime"])["datetime"])
            if dt_s.empty or dt_s.max() < need_through:
                need_refresh = True
        except Exception:
            need_refresh = True
    elif _WEATHER_CACHE is not None:
        any_df = next(iter(_WEATHER_CACHE.values()), pd.DataFrame())
        if any_df.empty or any_df.index.max() < need_through:
            need_refresh = True

    if need_refresh:
        try:
            import area_solar5_calendar_features as SCF
            SCF.update_solar5_parquet(backfill=not SOLAR5_PARQUET.is_file())
            _WEATHER_CACHE = None
        except Exception as e:
            print(f"  [TSFM Info] Solar5気象自動更新スキップ: {str(e)[:120]}")

    if _WEATHER_CACHE is None and SOLAR5_PARQUET.is_file():
        try:
            w = pd.read_parquet(SOLAR5_PARQUET, columns=["datetime", "area", "sol5_sw_wmean", "sol5_temp_wmean"])
            w["dt"] = pd.to_datetime(w["datetime"])
            by_ar: dict[str, pd.DataFrame] = {}
            for ar in [k for k in ALL_TARGETS if k != "system"]:
                sub = w[w["area"] == ar].drop_duplicates("dt", keep="last").set_index("dt")[["sol5_sw_wmean", "sol5_temp_wmean"]].sort_index()
                if not sub.empty:
                    by_ar[ar] = sub
            if len(by_ar) == 9:
                common_idx = by_ar["tokyo"].index
                by_ar["system"] = sum(by_ar[a].reindex(common_idx).ffill().bfill() for a in by_ar) / 9.0
                _WEATHER_CACHE = by_ar
        except Exception as e:
            print(f"  [TSFM Info] Solar5気象読込スキップ: {str(e)[:120]}")

    return _WEATHER_CACHE or {}


def _is_rest_mask(idx: pd.DatetimeIndex) -> np.ndarray:
    dates = pd.Series(idx.date, index=idx)
    hol_d = {
        d for d in set(dates.unique())
        if jpholiday.is_holiday(d) or (d.month == 1 and d.day <= 3) or (d.month == 12 and d.day >= 29)
    }
    return ((idx.dayofweek.to_numpy() >= 5) | dates.isin(hol_d).to_numpy(bool)).astype(np.float32)


def is_transition_regime_day(day: pd.Timestamp) -> bool:
    """週・祝日の切り替わり日 (月曜・土曜・祝日・祝日翌日・年末年始) を判定する。"""
    d = pd.Timestamp(day).date()
    prev_d = (pd.Timestamp(day) - pd.Timedelta(days=1)).date()
    is_hol = jpholiday.is_holiday(d) or (d.month == 1 and d.day <= 3) or (d.month == 12 and d.day >= 29)
    prev_hol = jpholiday.is_holiday(prev_d) or (prev_d.month == 1 and prev_d.day <= 3) or (prev_d.month == 12 and prev_d.day >= 29)
    return (d.weekday() in (0, 5)) or is_hol or prev_hol


def compute_regime_blend_weight(target_key: str, day: pd.Timestamp, base_pred_48: np.ndarray, mode: str = "chronos2") -> float:
    """局面別の動的ブレンド比率を算出する (厳密リークゼロ: 前日実績と事前予測のみ使用)。"""
    if mode == "bolt":
        return float(BOLT_FALLBACK_W.get(target_key, 0.08))

    w = float(CHRONOS_BLEND_W.get(target_key, 0.20))
    if is_transition_regime_day(day):
        w += 0.10

    # 前日確定平均価格からの大幅水準変化 (|mean(base_pred) - mean(lag1_actual)| >= 2.5 円)
    jm = _load_jepx_indexed()
    col = AREA_COL.get(target_key)
    if not jm.empty and col in jm.columns:
        p_start = pd.Timestamp(day).normalize() - pd.Timedelta(days=1)
        p_end = pd.Timestamp(day).normalize() - pd.Timedelta(minutes=30)
        l1 = pd.to_numeric(jm.loc[p_start:p_end, col], errors="coerce").dropna()
        if len(l1) >= 24:
            lvl_shift = abs(float(np.mean(base_pred_48)) - float(l1.mean()))
            if lvl_shift >= 2.5:
                w += 0.06

    return float(np.clip(w, 0.0, 0.36))


def _load_disk_cache(cache_key: str) -> tuple[dict[str, np.ndarray], str] | None:
    if not CACHE_FILE.is_file():
        return None
    try:
        obj = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        if obj.get("cache_key") != cache_key:
            return None
        mode = str(obj.get("mode", "chronos2"))
        preds = {k: np.asarray(v, dtype=float) for k, v in obj.get("preds", {}).items() if len(v) == 48}
        if len(preds) >= 9:
            return preds, mode
    except Exception:
        return None
    return None


def _save_disk_cache(cache_key: str, preds: dict[str, np.ndarray], mode: str) -> None:
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cache_key": cache_key,
            "mode": mode,
            "preds": {k: [round(float(x), 4) for x in v] for k, v in preds.items()},
        }
        CACHE_FILE.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def _predict_all_chronos2(day_norm: pd.Timestamp) -> tuple[dict[str, np.ndarray], str]:
    """全10系列の DAY1 (48コマ) を Chronos-2 (50% 共変量+CrossLearning + 50% 単変量) で一括推論する。"""
    h_start = day_norm - pd.Timedelta(days=21)
    cutoff = day_norm - pd.Timedelta(minutes=30)
    f_end = day_norm + pd.Timedelta(hours=23, minutes=30)

    jm = _load_jepx_indexed(need_through=cutoff)
    if jm.empty:
        return {}, "none"

    max_avail = jm.index.max()
    cache_key = f"v2_{day_norm.strftime('%Y-%m-%d')}_cut_{pd.Timestamp(max_avail).strftime('%Y%m%d%H%M')}"
    if cache_key in _MEM_PRED_CACHE:
        return _MEM_PRED_CACHE[cache_key]
    disk_hit = _load_disk_cache(cache_key)
    if disk_hit is not None:
        _MEM_PRED_CACHE[cache_key] = disk_hit
        return disk_hit

    h_idx = pd.date_range(h_start, cutoff, freq="30min")
    f_idx = pd.date_range(day_norm, f_end, freq="30min")
    full_span = pd.date_range(h_start - pd.Timedelta(days=2), f_end, freq="30min")

    price_series: dict[str, pd.Series] = {}
    for k, col in AREA_COL.items():
        if col not in jm.columns:
            continue
        s = pd.to_numeric(jm.loc[:cutoff, col], errors="coerce").dropna()
        if len(s) >= 48 * 7:
            price_series[k] = s.reindex(pd.date_range(h_start, cutoff, freq="30min")).interpolate(method="time").ffill().bfill()

    if not price_series:
        return {}, "none"

    pipe_c2 = _get_chronos2_pipeline()
    if pipe_c2 is not None:
        try:
            valid_keys = list(price_series.keys())
            univ_inputs = [price_series[k].to_numpy(np.float32) for k in valid_keys]
            q_u, _ = pipe_c2.predict_quantiles(inputs=univ_inputs, prediction_length=48, quantile_levels=[0.5], batch_size=16)
            univ_map = {
                valid_keys[i]: np.clip(q_u[i][0, :, 0].numpy().astype(float), 0.01, 300.0)
                for i in range(len(valid_keys))
            }

            # Build covariates (Solar5 weather + Calendar + JEPX VirtualPrice lag1d)
            w_map = _load_weather_by_area(need_through=f_end)
            vp_df = _load_virtualprice_indexed(need_through=cutoff)
            cov_xl_map: dict[str, np.ndarray] = {}

            if len(w_map) == 10 and len(valid_keys) == 10:
                rest_all = pd.Series(_is_rest_mask(full_span), index=full_span)
                if not vp_df.empty and "vp_buy5000" in vp_df.columns and "vp_sell1000" in vp_df.columns:
                    vp_al = vp_df[["vp_buy5000", "vp_sell1000"]].loc[:cutoff].reindex(full_span).ffill().fillna(0.0)
                    vp_l1 = vp_al.shift(48).ffill().fillna(0.0)
                else:
                    vp_l1 = pd.DataFrame({"vp_buy5000": 0.0, "vp_sell1000": 0.0}, index=full_span)

                h_list, f_list = [], []
                for k in valid_keys:
                    wk = w_map[k].reindex(full_span).interpolate(method="time").ffill().bfill()
                    wh, wf = wk.loc[h_idx], wk.loc[f_idx]
                    h_list.append(pd.DataFrame({
                        "item_id": k,
                        "timestamp": h_idx,
                        "target": price_series[k].to_numpy(np.float32),
                        "sw": wh["sol5_sw_wmean"].to_numpy(np.float32),
                        "temp": wh["sol5_temp_wmean"].to_numpy(np.float32),
                        "is_rest": rest_all.loc[h_idx].to_numpy(np.float32),
                        "vp_buy5000_l1": vp_l1.loc[h_idx, "vp_buy5000"].to_numpy(np.float32),
                        "vp_sell1000_l1": vp_l1.loc[h_idx, "vp_sell1000"].to_numpy(np.float32),
                    }))
                    f_list.append(pd.DataFrame({
                        "item_id": k,
                        "timestamp": f_idx,
                        "sw": wf["sol5_sw_wmean"].to_numpy(np.float32),
                        "temp": wf["sol5_temp_wmean"].to_numpy(np.float32),
                        "is_rest": rest_all.loc[f_idx].to_numpy(np.float32),
                        "vp_buy5000_l1": vp_l1.loc[f_idx, "vp_buy5000"].to_numpy(np.float32),
                        "vp_sell1000_l1": vp_l1.loc[f_idx, "vp_sell1000"].to_numpy(np.float32),
                    }))

                xl_df = pipe_c2.predict_df(
                    pd.concat(h_list, ignore_index=True),
                    future_df=pd.concat(f_list, ignore_index=True),
                    id_column="item_id",
                    timestamp_column="timestamp",
                    target="target",
                    prediction_length=48,
                    quantile_levels=[0.5],
                    batch_size=16,
                    cross_learning=True,
                )
                for k, g in xl_df.groupby("item_id", sort=False):
                    arr_k = np.clip(g.sort_values("timestamp")["0.5"].to_numpy(float), 0.01, 300.0)
                    if arr_k.shape == (48,) and np.isfinite(arr_k).all():
                        cov_xl_map[str(k)] = arr_k

            preds: dict[str, np.ndarray] = {}
            mode = "chronos2_hyb" if len(cov_xl_map) == len(valid_keys) else "chronos2_univ"
            for k in valid_keys:
                u_vec = univ_map[k]
                if k in cov_xl_map:
                    preds[k] = np.clip(0.50 * cov_xl_map[k] + 0.50 * u_vec, 0.01, 300.0)
                else:
                    preds[k] = u_vec

            _MEM_PRED_CACHE[cache_key] = (preds, mode)
            _save_disk_cache(cache_key, preds, mode)
            return preds, mode
        except Exception as e:
            print(f"  [TSFM Warning] Chronos-2 推論失敗 (Boltへフォールバック): {str(e)[:140]}")

    # Fallback: Chronos-Bolt univariate
    pipe_bolt = _get_bolt_pipeline()
    if pipe_bolt is not None:
        try:
            import torch
            valid_keys = list(price_series.keys())
            ctxs = [torch.tensor(price_series[k].to_numpy(np.float32)) for k in valid_keys]
            q_b, _ = pipe_bolt.predict_quantiles(inputs=ctxs, prediction_length=48, quantile_levels=[0.5])
            arr = np.clip(q_b[:, :, 0].numpy().astype(float), 0.01, 300.0)
            preds = {valid_keys[i]: arr[i] for i in range(len(valid_keys)) if arr[i].shape == (48,) and np.isfinite(arr[i]).all()}
            _MEM_PRED_CACHE[cache_key] = (preds, "bolt")
            return preds, "bolt"
        except Exception as e:
            print(f"  [TSFM Warning] Chronos-Bolt 推論スキップ: {str(e)[:140]}")

    return {}, "none"


def batch_predict_chronos_48(targets: list[str], day: pd.Timestamp) -> dict[str, np.ndarray]:
    """複数ターゲットの DAY1 (48コマ) 予測を一括生成・取得する (10系列Cross-Learning結果をキャッシュ共有)。"""
    day_norm = pd.Timestamp(day).normalize()
    all_preds, _ = _predict_all_chronos2(day_norm)
    return {k: all_preds[k] for k in targets if k in all_preds}


def blend_with_chronos(
    target_key: str,
    day: pd.Timestamp,
    base_pred_48: np.ndarray,
    precomputed: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, bool]:
    """局面別動的比率でベース予測配列 (48コマ) と Chronos-2 ハイブリッド予測をブレンドする。"""
    if len(base_pred_48) != 48:
        return base_pred_48, False

    day_norm = pd.Timestamp(day).normalize()
    all_preds, mode = _predict_all_chronos2(day_norm)
    ch_map = precomputed if (precomputed is not None and target_key in precomputed) else all_preds
    ch_vec = ch_map.get(target_key)
    if ch_vec is None or len(ch_vec) != 48 or not np.isfinite(ch_vec).all():
        return base_pred_48, False

    w = compute_regime_blend_weight(target_key, day_norm, np.asarray(base_pred_48, dtype=float), mode="bolt" if mode == "bolt" else "chronos2")
    if w <= 0.0:
        return base_pred_48, False

    blended = (1.0 - w) * np.asarray(base_pred_48, dtype=float) + w * np.asarray(ch_vec, dtype=float)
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
