#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tokyo Area Price DAY1 高速推論スクリプト v4 (事前学習済みモデル使用)
- models/tokyo_day1_v4_models.joblib を読み込み、推論のみを高速実行
- 特徴量209列、HGBスーパーアンサンブル + LightGBM物理ブロック + 連系線物理ディカップリング + 水準ドリフト補正を完全再現
- 出力値は predict_tokyo_day1_v4.py オンザフライ学習時とビット完全一致
"""
from __future__ import annotations
import argparse, sys, time
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, r"P:\エリアプライス2\学習")
import build_fast_eval_cache_tokyo_day1 as B
import fast_tune_tokyo_day1 as ft
import predict_tokyo_day1_v4 as PTV4

ROOT = Path(r"P:\エリアプライス2")
INTEG = ROOT / "database" / "統合データ"
OUT_DIR = ROOT / "予測"
MODEL_PATH = ROOT / "models" / "tokyo_day1_v4_models.joblib"


def predict_blocks_fast(fitted_dict: dict, Xte: np.ndarray, hte: np.ndarray) -> np.ndarray:
    p = np.zeros(len(Xte), dtype=float)
    used = np.zeros(len(p), dtype=bool)
    for hs, mdl in fitted_dict.items():
        if hs == "all":
            continue
        s = np.isin(hte, hs)
        if s.any():
            p[s] = mdl.predict(Xte[s])
            used |= s
    if not used.all() and "all" in fitted_dict:
        p[~used] = fitted_dict["all"].predict(Xte[~used])
    return p


def predict_lgb_fast(fitted_dict: dict, Xte: np.ndarray, hte: np.ndarray) -> np.ndarray:
    p = np.zeros(len(Xte), dtype=float)
    for hs, mdl in fitted_dict.items():
        s = np.isin(hte, hs)
        if s.any():
            p[s] = mdl.predict(Xte[s])
    return p


def predict_tokyo_day1_fast(day: pd.Timestamp, p_sys: np.ndarray, model_pkg: dict | None = None, save_latest: bool = True) -> pd.DataFrame:
    idx = pd.date_range(day, periods=48, freq="30min")
    assert len(p_sys) == 48, f"p_sys must have 48 slots, got {len(p_sys)}"

    if model_pkg is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"事前学習済みモデルが見つかりません: {MODEL_PATH}")
        model_pkg = joblib.load(MODEL_PATH)

    hgb_models = model_pkg["hgb_models"]
    lgb_models = model_pkg["lgb_models"]
    tok_feats = model_pkg["tok_feats"]
    prem_feats = model_pkg["prem_feats"]
    wq = float(model_pkg["wq"])
    wa = float(model_pkg["wa"])
    w_lgb_day = float(model_pkg["w_lgb_day"])
    w_lgb_night = float(model_pkg["w_lgb_night"])
    n_train = int(model_pkg.get("n_train", 45042))

    # 将来DAY1の特徴量（future_area_day1_area.parquet の東京の行）
    extra_df = None
    fa_path = INTEG / "future_area_day1_area.parquet"
    if fa_path.exists():
        try:
            fa = pd.read_parquet(fa_path)
            t_col = "target_datetime" if "target_datetime" in fa.columns else "datetime"
            fa[t_col] = pd.to_datetime(fa[t_col])
            sub = fa[(fa["area"] == "tokyo") & (fa[t_col].isin(idx))].copy()
            if len(sub) == 48:
                sub = sub.sort_values(t_col).reset_index(drop=True)
                sub["target_datetime"] = sub[t_col]
                extra_df = sub
        except Exception as e:
            print(f"  future_area_day1_area.parquet 読込警告: {e}")
    if extra_df is None:
        extra_df = pd.DataFrame({"target_datetime": idx})

    d, aux, _, _ = B.load_and_engineer_tokyo(extra=extra_df)
    t = pd.to_datetime(d["target_datetime"])
    te = (t >= idx[0]) & (t <= idx[-1])
    assert te.sum() == 48, f"テストコマ数が48ではありません: {te.sum()}"
    hte = t.dt.hour.to_numpy()[te]
    y_tok = d["target"].to_numpy(float)

    # スプレッド＆水準ドリフト特徴量 (確定D-1以前の価格から生成)
    l1_t_raw = pd.to_numeric(d["area_price_yen_kwh_lag1d"], errors="coerce").fillna(20.0).to_numpy(float)
    l1_s_raw = pd.to_numeric(d["システムプライス(円/kWh)_lag1d"], errors="coerce").fillna(20.0).to_numpy(float)
    l1_p_raw = l1_t_raw - l1_s_raw

    d["_tmp_l1_tok"] = l1_t_raw
    d["_tmp_l1_sys"] = l1_s_raw
    d["_tmp_l1_prem"] = l1_p_raw
    d["_date"] = t.dt.normalize()

    daily_summary = d.groupby("_date").agg({
        "_tmp_l1_tok": "mean",
        "_tmp_l1_sys": "mean",
        "_tmp_l1_prem": "mean",
    }).sort_index()

    for span in [3, 7, 14, 28]:
        daily_summary[f"tok_price_ewma_{span}d"] = daily_summary["_tmp_l1_tok"].ewm(span=span, min_periods=2).mean()
        daily_summary[f"sys_price_ewma_{span}d"] = daily_summary["_tmp_l1_sys"].ewm(span=span, min_periods=2).mean()
        daily_summary[f"prem_spread_ewma_{span}d"] = daily_summary["_tmp_l1_prem"].ewm(span=span, min_periods=2).mean()

    daily_summary["prem_momentum_3_14"] = daily_summary["prem_spread_ewma_3d"] - daily_summary["prem_spread_ewma_14d"]
    daily_summary["prem_momentum_7_28"] = daily_summary["prem_spread_ewma_7d"] - daily_summary["prem_spread_ewma_28d"]
    daily_summary["tok_price_momentum_3_14"] = daily_summary["tok_price_ewma_3d"] - daily_summary["tok_price_ewma_14d"]
    daily_summary["tok_sys_ratio_ewma_7d"] = daily_summary["tok_price_ewma_7d"] / (daily_summary["sys_price_ewma_7d"].clip(lower=1.0))

    new_drift_feats = [c for c in daily_summary.columns if "ewma" in c or "momentum" in c or "ratio" in c]
    d = d.merge(daily_summary[new_drift_feats], on="_date", how="left")

    # 東京 Wind/Pop/JEPX入札傾き特徴量を結合 (OOF検証済み: WP + VP ブロック)
    try:
        import area_wind_pop_hjks_features as WPHV
        wphv_cols = list(WPHV.WP_BASE_COLS + WPHV.WP_DIFF_COLS + WPHV.VP_COLS)
        wphv_all = WPHV.build_wind_pop_hjks_vp_features(pd.DatetimeIndex(t), "tokyo")[wphv_cols].reset_index(drop=True)
        for c_wp in wphv_cols:
            d[c_wp] = wphv_all[c_wp].to_numpy(dtype=np.float32)
    except Exception as e_wp:
        print(f"  [WindPopVP Warning] 東京特徴量結合スキップ: {e_wp}")
    for c_need in set(tok_feats) | set(prem_feats):
        if c_need not in d.columns:
            d[c_need] = np.nan

    na_tok = int((d.loc[te, tok_feats].isna().sum() > 0).sum())
    na_prem = int((d.loc[te, prem_feats].isna().sum() > 0).sum())
    print(f"  [Tokyo Fast] DAY1={day.strftime('%Y-%m-%d')} tok_feats={len(tok_feats)}(欠損列={na_tok}) prem_feats={len(prem_feats)}(欠損列={na_prem})")

    X_tok_te = d.loc[te, tok_feats].to_numpy(dtype=np.float32)
    X_prem_te = d.loc[te, prem_feats].to_numpy(dtype=np.float32)

    anc_cal_tok = aux["anc_cal_tok"][te]
    anc_sim_tok = aux["anc_sim_tok"][te]
    anc_cal_prem = aux["anc_cal_prem"][te]
    anc_cal_z07 = aux["anc_cal_z07"][te]
    anc_sim_z07 = aux["anc_sim_z07"][te]
    l1_lag = d["area_price_yen_kwh_lag1d"].to_numpy(float)[te]

    c = {}
    for k, fitted in hgb_models.items():
        X = X_prem_te if ("prem" in k or "z07" in k) else X_tok_te
        base = anc_sim_tok if ("sim_tok" in k or "tok_sim" in k) else (
               anc_sim_z07 if ("sim_z07" in k or "z07_sim" in k) else (
               anc_cal_prem if "prem_cal" in k else (
               anc_cal_z07 if "z07_cal" in k else (
               l1_lag if "lag1" in k else anc_cal_tok))))
        c[k] = base + predict_blocks_fast(fitted, X, hte)

    c["anc_sim"] = anc_sim_tok
    c["anc_sim_z07"] = anc_sim_z07
    c["anc_cal"] = anc_cal_tok
    c["anc_cal_sys"] = aux["anc_cal_sys"][te]

    comp = ft.components(c, p_sys)
    v4_hgb = ft.final_pred(comp, wq, wa)

    lgb_tok_q60 = anc_cal_tok + predict_lgb_fast(lgb_models["q60"], X_tok_te, hte)
    lgb_tok_q65 = anc_cal_tok + predict_lgb_fast(lgb_models["q65"], X_tok_te, hte)
    lgb_tok_sim_q65 = anc_sim_tok + predict_lgb_fast(lgb_models["sim_q65"], X_tok_te, hte)
    lgb_tok_l1 = anc_cal_tok + predict_lgb_fast(lgb_models["l1"], X_tok_te, hte)
    lgb_direct = 0.40 * lgb_tok_q60 + 0.30 * lgb_tok_q65 + 0.20 * lgb_tok_sim_q65 + 0.10 * lgb_tok_l1

    # 関東太陽光集中5地点 + カレンダー2変数ペア CatBoost ブレンド (OOS検証: -0.057円改善)
    cat_tok_used = False
    if "cat_sol5_model" in model_pkg and "cat_tok_feats" in model_pkg:
        try:
            import area_solar5_calendar_features as SCF
            w_cat_s5 = float(model_pkg.get("w_cat_sol5", 0.35))
            cat_f = model_pkg["cat_tok_feats"]
            d_te_df = d.loc[te].copy().set_index("target_datetime")
            enh_tok = SCF.build_enhanced_area_features(pd.DatetimeIndex(d_te_df.index), "tokyo", include_zero_hist=False)
            for col_e in enh_tok.columns:
                if col_e not in d_te_df.columns:
                    d_te_df[col_e] = enh_tok[col_e]
            for col_c in cat_f:
                if col_c not in d_te_df.columns:
                    d_te_df[col_c] = np.nan
            X_cat_te = d_te_df[cat_f].to_numpy(dtype=np.float32, na_value=np.nan)
            p_cat_sol5 = anc_cal_tok + model_pkg["cat_sol5_model"].predict(X_cat_te)
            lgb_direct = (1.0 - w_cat_s5) * lgb_direct + w_cat_s5 * p_cat_sol5
            cat_tok_used = True
            print(f"  [Solar5+CatBoost] 東京5地点太陽光+ペア特徴量 CatBoost (w={w_cat_s5:.2f}) ブレンド適用")
        except Exception as e_ct:
            print(f"  [Solar5+CatBoost Warning] 東京CatBoostスキップ: {e_ct}")

    slot = np.arange(48)
    is_day = ((slot >= 14) & (slot <= 41)).astype(float)
    w_lgb = is_day * w_lgb_day + (1.0 - is_day) * w_lgb_night
    pred_final = (1.0 - w_lgb) * v4_hgb + w_lgb * lgb_direct

    # 連系線物理ディカップリング (predict_tokyo_day1_v4.py と完全一致)
    if "ic_fc_bwd_free" in d.columns:
        fc_bwd_free = pd.to_numeric(d["ic_fc_bwd_free"], errors="coerce").to_numpy(float)[te]
        fc_bwd_free = np.where(np.isnan(fc_bwd_free), 999.0, fc_bwd_free)
    else:
        fc_bwd_free = np.full(48, 999.0)

    tok_cal = 0.20 * c["pred_tok_cal_day"] + 0.25 * c["pred_tok_cal_wide"] + 0.25 * c["pred_tok_cal_wide_deep"] + 0.15 * c["pred_tok_cal_blk4"] + 0.15 * c["pred_tok_cal_blk6"]
    tok_sim = 0.55 * c["pred_tok_sim_wide"] + 0.45 * c["pred_tok_sim_blk6"]
    tok_lag1 = 0.60 * c["pred_tok_lag1_wide"] + 0.40 * c["pred_tok_lag1_blk6"]
    hgb_direct_l1 = (0.30 * tok_cal + 0.15 * tok_sim + 0.10 * tok_lag1) / 0.55
    hgb_direct_q65 = 0.60 * c["pred_tok_cal_q65"] + 0.40 * c["pred_tok_sim_q65"]
    hgb_direct = 0.70 * hgb_direct_q65 + 0.20 * hgb_direct_l1 + 0.10 * c["anc_cal"]
    pure_direct = 0.50 * hgb_direct + 0.50 * lgb_direct

    is_sat = (is_day == 1) & (fc_bwd_free <= 200.0)
    pred_final = np.where(is_sat, 0.40 * v4_hgb + 0.60 * pure_direct, pred_final)

    # 時系列基盤モデル (Chronos-2 Cov+XL+Univ 動的ブレンド) (ドリフト前の生予測に統合し履歴の一貫性を維持)
    ch_used = False
    try:
        import tsfm_snow_enhancer as TSE
        w_eff = TSE.compute_regime_blend_weight("tokyo", day, pred_final)
        pred_final, ch_used = TSE.blend_with_chronos("tokyo", day, pred_final)
        if ch_used:
            print(f"  [TSFM] 東京 Chronos-2 (Cov+XL+Univ, w_dyn={w_eff:.2f}) ブレンド適用")
    except Exception as e_ts:
        print(f"  [TSFM Info] 東京 Chronos-2 スキップ: {e_ts}")

    # 水準ドリフト補正 + LLM相場レジーム診断補正 (predict_tokyo_day1_v4.py と完全一致 + 履歴更新)
    pred_raw = pred_final.copy()
    drift_bias = 0.0
    try:
        m_act = (t < idx[0]).to_numpy()
        actual = pd.DataFrame({"target_datetime": t[m_act].to_numpy(), "y": y_tok[m_act]}).dropna()
        drift_bias = PTV4.compute_drift_bias(actual, day)
    except Exception as e:
        print(f"  [Drift Warning] ドリフト補正をスキップ: {e}")

    k_mult = 1.0
    tok_adv = None
    try:
        import llm_market_regime_advisor as LRA
        tok_adv = LRA.load_llm_regime_advice_for_day(day).get("tokyo")
        if tok_adv:
            k_mult = float(np.clip(tok_adv.get("drift_k_multiplier", 1.0), 0.25, 1.30))
    except Exception:
        LRA = None  # type: ignore

    eff_k = PTV4.DRIFT_K * k_mult
    drift_adj_val = float(np.clip(eff_k * drift_bias, -2.8, 2.8))
    pred_final = pred_raw + drift_adj_val
    llm_off_mean = 0.0
    if tok_adv and LRA is not None:
        pred_final, llm_off_mean = LRA.apply_llm_slot_offsets(pred_final, idx, tok_adv)
    pred_final = np.clip(pred_final, 0.01, None)
    print(f"  [Drift] 東京水準ドリフト補正: bias={drift_bias:+.3f} 円 x k={eff_k:.3f}(mult={k_mult:.2f}) -> {drift_adj_val:+.3f} 円 (LLM_off={llm_off_mean:+.3f})")
    PTV4.update_pred_history(idx, pred_raw)

    res_df = pd.DataFrame({
        "target_datetime": idx,
        "area": "tokyo",
        "predicted_price_yen_kwh": pred_final,
        "hgb_super": v4_hgb,
        "lgb_physical": lgb_direct,
        "direct": comp["l1"],
        "reconstructed": comp["q65"],
        "system_pred": p_sys,
        "premium_pred": pred_final - p_sys,
        "anchor_lag1d": l1_lag,
        "model_used": "v5_tokyo_grand_ensemble(fast_inference)" + ("+Solar5Cat" if cat_tok_used else "") + ("+Chronos08" if ch_used else ""),
        "pred_raw_before_drift": pred_raw,
        "drift_adjust": drift_adj_val + llm_off_mean,
        "forecast_created_at": datetime.now().astimezone().isoformat(),
        "train_rows": n_train,
    })

    if save_latest:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(OUT_DIR / f"forecast_tokyo_day1_v4_{day.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")
        res_df.to_csv(OUT_DIR / "forecast_tokyo_day1_v4_latest.csv", index=False, encoding="utf-8-sig")

    return res_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="予測対象日 (YYYY-MM-DD)")
    ap.add_argument("--system", type=Path, default=OUT_DIR / "forecast_system_day1_occto_latest.csv")
    a = ap.parse_args()

    sysf = pd.read_csv(a.system, encoding="utf-8-sig")
    sysf["target_datetime"] = pd.to_datetime(sysf["target_datetime"])
    day = pd.Timestamp(a.date) if a.date else sysf["target_datetime"].min().normalize()

    sub = sysf[(sysf["target_datetime"] >= day) & (sysf["target_datetime"] < day + pd.Timedelta(days=1))].copy()
    sub = sub.sort_values("target_datetime").reset_index(drop=True)
    assert len(sub) == 48, f"システム予測が48コマありません: {len(sub)}"
    sys_c = "predicted_price_yen_kwh" if "predicted_price_yen_kwh" in sub.columns else "predicted_system_price_yen_kwh"
    p_sys = sub[sys_c].to_numpy(float)

    t0 = time.time()
    res = predict_tokyo_day1_fast(day, p_sys, save_latest=True)
    print(f"Tokyo DAY1 高速推論完了: {time.time() - t0:.2f} 秒 (平均: {res['predicted_price_yen_kwh'].mean():.2f} 円)")


if __name__ == "__main__":
    main()
