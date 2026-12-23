#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""事前学習済み軽量モデル群の一括エクスポートスクリプト v5 (Grand Ensemble v5: Solar5 + CalPair + CatBoost + ZeroPrice)
- 全8エリアモデル (models/area_models_8area.joblib):
    - 価格モデル: HGB + 5物理ブロック LightGBM (MAE/q65) + ウォークフォワード検証済み6エリアで CatBoost (Huber Smooth-L1) 統合
    - ゼロ価格モデル: 過去100コマ以上発生エリアでの昼帯(07:00-16:30) 0.01円/kWh 分類モデル (関西: CatBoost / 他7エリア: LightGBM)
- 東京DAY1 Grand Ensemble v5 モデル (models/tokyo_day1_v4_models.joblib):
    - 東京専用の 20系統HGB + 4系統物理ブロックLGB + 関東5地点太陽光CatBoost モデル群を保存。
"""
from __future__ import annotations
import joblib, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier

sys.path.insert(0, r"P:\エリアプライス2\学習")
import evaluate_area_premium_day1_clean_rolling as E
import predict_area_day1_recon as PAR
import predict_tokyo_day1_v4 as PTV4
import build_fast_eval_cache_tokyo_day1 as B
import area_solar5_calendar_features as SCF
import occto_area_ic_updater as OCU

ROOT = Path(r"P:\エリアプライス2")
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

BLOCKS_PHYSICAL = [
    [0, 1, 2, 3, 4, 5, 6],       # 0: Night baseline
    [7, 8],                      # 1: Morning ramp
    [9, 10, 11, 12, 13, 14],     # 2: Solar peak
    [15, 16, 17, 18, 19],        # 3: Evening lighting ramp & thermal peak
    [20, 21, 22, 23],            # 4: Late night decay
]


def _fast_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    arr = df[cols].to_numpy(dtype=np.float32, na_value=np.nan)
    bad = ~np.isfinite(arr)
    if bad.any():
        arr = arr.copy()
        arr[bad] = np.nan
    return arr


def compute_recency_sample_weights(timestamps, ref_day: pd.Timestamp) -> np.ndarray:
    """直近相場（厳寒朝ピーク・継続分断レジーム）を重視しつつ過去冬期も保持するサンプル重みを返す。"""
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps))
    age_days = np.maximum(0.0, (pd.Timestamp(ref_day) - ts).total_seconds().to_numpy(float) / 86400.0)
    w = 0.40 + 0.60 * np.exp(-age_days / 180.0)
    w = np.where(age_days <= 35.0, w * 1.35, w)
    w = np.where((age_days <= 45.0) & (ts.hour.to_numpy() <= 8), w * 1.15, w)
    w = w / float(np.mean(w))
    return w.astype(np.float32)


def train_lgb_blocks(Xtr, htr, ytr, objective="mae", alpha=0.65, n_est=180, lr=0.045, leaf=31, seed=42, sample_weight=None):
    """5物理ブロックごとの LightGBM モデル辞書を学習して返す"""
    valid = np.isfinite(ytr)
    block_models = {}
    for b_idx, hs in enumerate(BLOCKS_PHYSICAL):
        m = np.isin(htr, hs) & valid
        if m.sum() > 300:
            mdl = lgb.LGBMRegressor(
                objective=objective,
                alpha=alpha if objective == "quantile" else 0.5,
                n_estimators=n_est,
                learning_rate=lr,
                num_leaves=leaf,
                max_bin=127,
                min_child_samples=25,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.75,
                n_jobs=4,
                random_state=seed,
                verbose=-1
            )
            if sample_weight is not None:
                mdl.fit(Xtr[m], ytr[m], sample_weight=sample_weight[m])
            else:
                mdl.fit(Xtr[m], ytr[m])
            block_models[b_idx] = mdl
        else:
            block_models[b_idx] = float(np.nanmedian(ytr[valid]))
    return block_models


def train_catboost_price(Xtr: np.ndarray, ytr: np.ndarray, seed: int = 42, sample_weight=None) -> CatBoostRegressor:
    valid = np.isfinite(ytr)
    mdl = CatBoostRegressor(
        loss_function="Huber:delta=2.5",
        iterations=360,
        learning_rate=0.055,
        depth=6,
        border_count=64,
        rsm=0.45,
        l2_leaf_reg=4.0,
        random_seed=seed,
        thread_count=4,
        verbose=False,
    )
    if sample_weight is not None:
        mdl.fit(Xtr[valid], ytr[valid], sample_weight=sample_weight[valid])
    else:
        mdl.fit(Xtr[valid], ytr[valid])
    return mdl


def train_zero_price_classifier(Xtr_z: np.ndarray, htr: np.ndarray, y_actual_tr: np.ndarray, clf_kind: str):
    """昼帯 (07:00〜16:30) における 0.01円/kWh 約定判定分類モデルを学習する (過去100コマ以上条件)"""
    day_m = (htr >= 7) & (htr <= 16) & np.isfinite(y_actual_tr)
    yz = (y_actual_tr[day_m] <= 0.02).astype(int)
    n_pos = int(yz.sum())
    if n_pos < 100:
        return None, n_pos
    if clf_kind == "cat":
        clf = CatBoostClassifier(
            iterations=280,
            learning_rate=0.055,
            depth=5,
            border_count=64,
            rsm=0.45,
            l2_leaf_reg=4.0,
            random_seed=42,
            thread_count=4,
            verbose=False,
        )
    else:
        clf = lgb.LGBMClassifier(
            n_estimators=190,
            learning_rate=0.045,
            num_leaves=31,
            max_bin=63,
            min_child_samples=25,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.55,
            n_jobs=4,
            random_state=42,
            verbose=-1,
        )
    clf.fit(Xtr_z[day_m], yz)
    return clf, n_pos


def export_8area_models():
    t0 = time.time()
    AREAS = ["hokkaido", "tohoku", "chubu", "hokuriku", "kansai", "chugoku", "shikoku", "kyushu"]
    day = pd.Timestamp.today().normalize()

    # OCCTO読込を1回キャッシュ
    _occ_static = OCU.load_occto_merged(include_live_downloads=False)
    orig_occ_fn = OCU.load_occto_merged
    OCU.load_occto_merged = lambda include_live_downloads=False, **kw: _occ_static

    models = {}
    print(f"=== 全8エリア Grand Ensemble v5 モデルの事前学習＆保存開始 ({day.strftime('%Y-%m-%d')}) ===", flush=True)
    try:
        for ar in AREAS:
            t_ar = time.time()
            use_sol_cat = (ar in PAR.SOLAR5_CAT_AREAS)
            w_cat = float(PAR.CAT_PRICE_WEIGHT.get(ar, 0.0)) if use_sol_cat else 0.0
            A, acol, ca, P, pcol, cp = PAR.prep(ar, include_solar5_calpair=use_sol_cat)

            lim = day + pd.Timedelta(days=1)
            ya = A["target"].to_numpy(float)
            anchor_col = "anc_cal_area" if "anc_cal_area" in A.columns else acol
            alag = pd.to_numeric(A[anchor_col], errors="coerce").to_numpy(float)
            yp = P.reindex(A.index)["target"].to_numpy(float)
            trb = np.asarray(A.index < lim)
            tr_a = trb & np.isfinite(alag) & np.isfinite(ya)
            tr_p = trb & np.isfinite(yp)

            aX = _fast_matrix(A, ca)
            pX = _fast_matrix(P.reindex(A.index), cp)
            HP = PAR.HP

            htr_a = A.index.hour.to_numpy()[tr_a]
            htr_p = A.index.hour.to_numpy()[tr_p]
            res_a = ya[tr_a] - alag[tr_a]
            sw_a = compute_recency_sample_weights(A.index[tr_a], day)
            sw_p = compute_recency_sample_weights(A.index[tr_p], day)

            # 1. HGB (全体)
            m_a = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=HP.max_iter, learning_rate=HP.learning_rate,
                max_leaf_nodes=HP.max_leaf_nodes, min_samples_leaf=HP.min_samples_leaf, l2_regularization=HP.l2,
                early_stopping=True, validation_fraction=0.1, random_state=HP.random_state
            )
            m_a.fit(aX[tr_a], res_a, sample_weight=sw_a)

            m_p = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=HP.max_iter, learning_rate=HP.learning_rate,
                max_leaf_nodes=HP.max_leaf_nodes, min_samples_leaf=HP.min_samples_leaf, l2_regularization=HP.l2,
                early_stopping=True, validation_fraction=0.1, random_state=HP.random_state
            )
            m_p.fit(pX[tr_p], yp[tr_p], sample_weight=sw_p)

            # 2. LightGBM 5物理ブロック (MAE & q65)
            lgb_dir_mae = train_lgb_blocks(aX[tr_a], htr_a, res_a, objective="mae", seed=42, sample_weight=sw_a)
            lgb_dir_q65 = train_lgb_blocks(aX[tr_a], htr_a, res_a, objective="quantile", alpha=0.65, seed=42, sample_weight=sw_a)
            lgb_prem_mae = train_lgb_blocks(pX[tr_p], htr_p, yp[tr_p], objective="mae", seed=42, sample_weight=sw_p)
            lgb_prem_q65 = train_lgb_blocks(pX[tr_p], htr_p, yp[tr_p], objective="quantile", alpha=0.65, seed=42, sample_weight=sw_p)

            entry = {
                "direct_model": m_a,
                "premium_model": m_p,
                "direct_lgb_mae": lgb_dir_mae,
                "direct_lgb_q65": lgb_dir_q65,
                "premium_lgb_mae": lgb_prem_mae,
                "premium_lgb_q65": lgb_prem_q65,
                "w_cat": w_cat,
                "ca": ca,
                "cp": cp,
                "acol": acol,
                "anchor_type": "anc_cal" if ar in PAR.CAL_ANCHOR_AREAS else "lag1d",
                "blend_w": PAR.AREA_BLEND_W.get(ar, 0.5),
                "trained_at": day.strftime("%Y-%m-%d"),
                "recency_weighted": True,
                "train_max_dt": str(A.index[tr_a].max()),
                "n_direct": int(tr_a.sum()),
                "n_premium": int(tr_p.sum()),
                "version": "v5_grand_ensemble_solar5_cat_zero",
            }

            # 3. 検証済み6エリアの CatBoost 価格モデル統合
            if w_cat > 0.0:
                entry["direct_cat"] = train_catboost_price(aX[tr_a], res_a, seed=42, sample_weight=sw_a)
                entry["premium_cat"] = train_catboost_price(pX[tr_p], yp[tr_p], seed=43, sample_weight=sw_p)

            # 4. 条件付きゼロ価格 (0.01円/kWh) 分類モデル (Solar5 + CalPair + ZeroHist を入力)
            clf_kind = PAR.ZERO_PRICE_CLF_TYPE.get(ar)
            n_z_pos = 0
            if clf_kind:
                enh_z = SCF.build_enhanced_area_features(A.index, ar, include_zero_hist=True)
                add_z = [c for c in enh_z.columns if c not in A.columns]
                Az = pd.concat([A, enh_z[add_z]], axis=1) if add_z else A
                ca_zero = list(dict.fromkeys(ca + list(enh_z.columns)))
                Xz = _fast_matrix(Az, ca_zero)
                z_clf, n_z_pos = train_zero_price_classifier(Xz[tr_a], htr_a, ya[tr_a], clf_kind)
                if z_clf is not None:
                    entry["zero_clf"] = z_clf
                    entry["zero_clf_kind"] = clf_kind
                    entry["ca_zero"] = ca_zero
                    entry["zero_thr"] = PAR.ZERO_PRICE_PROB_THR
                    entry["zero_hist_pos"] = n_z_pos

            models[ar] = entry
            print(
                f"  OK {ar:8s}: Grand Ensemble v5 学習完了 (w_cat={w_cat:.2f}, zero_clf={clf_kind if entry.get('zero_clf') else 'none'}[pos={n_z_pos}], {time.time() - t_ar:.1f}s)",
                flush=True,
            )
    finally:
        OCU.load_occto_merged = orig_occ_fn

    out_path = MODELS_DIR / "area_models_8area.joblib"
    joblib.dump(models, out_path, compress=3)
    print(f"[完了] 8エリア Grand Ensemble v5 モデル保存: {out_path.stat().st_size / (1024*1024):.2f} MB ({time.time() - t0:.1f}s)", flush=True)


def _fit_hgb_blocks_dict(Xtr, htr, rtr, blocks, loss="absolute_error", quantile=None, iter_scale=0.35, leaf=31, lr=0.045, it=450, msl=35, seed=0, sample_weight=None):
    fitted = {}
    valid_tr = np.isfinite(rtr)
    covered = set()
    for hs in blocks:
        m = np.isin(htr, hs) & valid_tr
        if m.sum() > 400:
            mdl = B.mk_model(loss=loss, quantile=quantile, iter_scale=iter_scale, seed=seed, leaf=leaf, lr=lr, it=it, msl=msl)
            if sample_weight is not None:
                mdl.fit(Xtr[m], rtr[m], sample_weight=sample_weight[m])
            else:
                mdl.fit(Xtr[m], rtr[m])
            fitted[tuple(hs)] = mdl
            covered.update(hs)
    if len(covered) < 24:
        mdl = B.mk_model(loss=loss, quantile=quantile, iter_scale=iter_scale, seed=seed, leaf=leaf, lr=lr, it=it, msl=msl)
        if sample_weight is not None:
            mdl.fit(Xtr[valid_tr], rtr[valid_tr], sample_weight=sample_weight[valid_tr])
        else:
            mdl.fit(Xtr[valid_tr], rtr[valid_tr])
        fitted["all"] = mdl
    return fitted


def _fit_tokyo_lgb_dict(Xtr, htr, rtr, blocks, objective="mae", alpha=0.5, n_est=180, lr=0.045, leaf=31, seed=42, sample_weight=None):
    fitted = {}
    valid_tr = np.isfinite(rtr)
    for hs in blocks:
        m = np.isin(htr, hs) & valid_tr
        if m.sum() > 400:
            mdl = lgb.LGBMRegressor(
                objective=objective,
                alpha=alpha,
                n_estimators=n_est,
                learning_rate=lr,
                num_leaves=leaf,
                max_bin=127,
                min_child_samples=25,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.75,
                n_jobs=4,
                random_state=seed,
                verbose=-1,
            )
            if sample_weight is not None:
                mdl.fit(Xtr[m], rtr[m], sample_weight=sample_weight[m])
            else:
                mdl.fit(Xtr[m], rtr[m])
            fitted[tuple(hs)] = mdl
    return fitted


def export_tokyo_models(iter_scale: float = 0.35):
    t0 = time.time()
    print("\n=== 東京DAY1 Grand Ensemble v5 モデルの事前学習＆保存開始 ===", flush=True)
    d, aux, cand_cols, must_keep = B.load_and_engineer_tokyo(extra=None)
    t = pd.to_datetime(d["target_datetime"])

    l1_t_raw = pd.to_numeric(d["area_price_yen_kwh_lag1d"], errors="coerce").fillna(20.0).to_numpy(float)
    l1_s_raw = pd.to_numeric(d["システムプライス(円/kWh)_lag1d"], errors="coerce").fillna(20.0).to_numpy(float)
    l1_p_raw = l1_t_raw - l1_s_raw
    d["_tmp_l1_tok"] = l1_t_raw
    d["_tmp_l1_sys"] = l1_s_raw
    d["_tmp_l1_prem"] = l1_p_raw
    d["_date"] = t.dt.normalize()

    daily_summary = d.groupby("_date").agg({"_tmp_l1_tok": "mean", "_tmp_l1_sys": "mean", "_tmp_l1_prem": "mean"}).sort_index()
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

    # 関東太陽光集中5地点 + カレンダー2変数ペア特徴量を追加 (CatBoost用)
    enh_tok = SCF.build_enhanced_area_features(pd.DatetimeIndex(t), "tokyo", include_zero_hist=False).reset_index(drop=True)
    add_sol_cols = [c for c in enh_tok.columns if c not in d.columns]
    if add_sol_cols:
        d = pd.concat([d, enh_tok[add_sol_cols]], axis=1)

    # 東京 OOF検証済みブロック (風力風速 + 人口気温/HDD + JEPX入札カーブ局所傾き＆交差。HJKSは東京OOFで+0.031悪化のため除外)
    import area_wind_pop_hjks_features as WPHV
    tok_wphv_cols = list(WPHV.WP_BASE_COLS + WPHV.WP_DIFF_COLS + WPHV.VP_COLS)
    wphv_tok = WPHV.build_wind_pop_hjks_vp_features(pd.DatetimeIndex(t), "tokyo")[tok_wphv_cols].reset_index(drop=True)
    add_wphv_cols = [c for c in tok_wphv_cols if c not in d.columns]
    if add_wphv_cols:
        d = pd.concat([d, wphv_tok[add_wphv_cols]], axis=1)

    tr = d["target"].notna().to_numpy(bool)
    htr = t.dt.hour.to_numpy()[tr]
    y_tok = d["target"].to_numpy(float)
    y_sys = d["y_sys"].to_numpy(float)
    y_prem = d["y_prem"].to_numpy(float)
    y_z07 = y_tok - 0.70 * y_sys

    res_tok_cal = y_tok - aux["anc_cal_tok"]
    res_tok_sim = y_tok - aux["anc_sim_tok"]
    res_tok_lag1 = y_tok - d["area_price_yen_kwh_lag1d"].to_numpy(float)
    res_prem_cal = y_prem - aux["anc_cal_prem"]
    res_z07_cal = y_z07 - aux["anc_cal_z07"]
    res_z07_sim = y_z07 - aux["anc_sim_z07"]

    wq, wa, tok_feats_saved, prem_feats_saved, w_lgb_day, w_lgb_night = PTV4.load_calib()
    if tok_feats_saved and all(c in d.columns for c in tok_feats_saved):
        tok_feats = tok_feats_saved
    else:
        tok_feats = B.select_top_features(d, cand_cols, res_tok_cal, must_keep, top_k=195)
    tok_feats = sorted(list(set(tok_feats) | set(new_drift_feats) | set(tok_wphv_cols)))
    cat_tok_feats = list(dict.fromkeys(tok_feats + list(enh_tok.columns)))

    if prem_feats_saved and all(c in d.columns for c in prem_feats_saved):
        prem_feats = prem_feats_saved
    else:
        prem_feats = B.select_top_features(d, cand_cols, res_prem_cal, must_keep, top_k=195)

    X_tok = d.loc[tr, tok_feats].to_numpy(dtype=np.float32)
    X_prem = d.loc[tr, prem_feats].to_numpy(dtype=np.float32)
    X_cat_tok = d.loc[tr, cat_tok_feats].to_numpy(dtype=np.float32)

    DAY_SPLIT = [B.DAY, [h for h in range(24) if h not in B.DAY]]
    WIDE_SPLIT = [B.WIDE, [h for h in range(24) if h not in B.WIDE]]

    ref_day = pd.Timestamp.today().normalize()
    sw_tok = compute_recency_sample_weights(t[tr], ref_day)

    print(f"  東京 HGB (20系統) + LightGBM (4系統) + 5地点太陽光CatBoost 学習中 (n_train={int(tr.sum()):,}, recency_weighted=True)...", flush=True)
    hgb_models = {
        "pred_tok_cal_day": _fit_hgb_blocks_dict(X_tok, htr, res_tok_cal[tr], DAY_SPLIT, iter_scale=iter_scale, seed=10, sample_weight=sw_tok),
        "pred_tok_cal_wide": _fit_hgb_blocks_dict(X_tok, htr, res_tok_cal[tr], WIDE_SPLIT, iter_scale=iter_scale, seed=11, sample_weight=sw_tok),
        "pred_tok_cal_wide_deep": _fit_hgb_blocks_dict(X_tok, htr, res_tok_cal[tr], WIDE_SPLIT, iter_scale=iter_scale, leaf=47, lr=0.035, it=520, msl=28, seed=12, sample_weight=sw_tok),
        "pred_tok_cal_blk4": _fit_hgb_blocks_dict(X_tok, htr, res_tok_cal[tr], B.BLOCKS4, iter_scale=iter_scale, seed=13, sample_weight=sw_tok),
        "pred_tok_cal_blk6": _fit_hgb_blocks_dict(X_tok, htr, res_tok_cal[tr], B.BLOCKS6, iter_scale=iter_scale, seed=14, sample_weight=sw_tok),
        "pred_tok_cal_q65": _fit_hgb_blocks_dict(X_tok, htr, res_tok_cal[tr], WIDE_SPLIT, loss="quantile", quantile=0.65, iter_scale=iter_scale, seed=15, sample_weight=sw_tok),
        "pred_tok_sim_wide": _fit_hgb_blocks_dict(X_tok, htr, res_tok_sim[tr], WIDE_SPLIT, iter_scale=iter_scale, seed=17, sample_weight=sw_tok),
        "pred_tok_sim_blk6": _fit_hgb_blocks_dict(X_tok, htr, res_tok_sim[tr], B.BLOCKS6, iter_scale=iter_scale, seed=18, sample_weight=sw_tok),
        "pred_tok_sim_q65": _fit_hgb_blocks_dict(X_tok, htr, res_tok_sim[tr], WIDE_SPLIT, loss="quantile", quantile=0.65, iter_scale=iter_scale, seed=19, sample_weight=sw_tok),
        "pred_tok_lag1_wide": _fit_hgb_blocks_dict(X_tok, htr, res_tok_lag1[tr], WIDE_SPLIT, iter_scale=iter_scale, seed=20, sample_weight=sw_tok),
        "pred_tok_lag1_blk6": _fit_hgb_blocks_dict(X_tok, htr, res_tok_lag1[tr], B.BLOCKS6, iter_scale=iter_scale, seed=21, sample_weight=sw_tok),
        "pred_prem_cal_wide": _fit_hgb_blocks_dict(X_prem, htr, res_prem_cal[tr], WIDE_SPLIT, iter_scale=iter_scale, seed=30, sample_weight=sw_tok),
        "pred_prem_cal_blk6": _fit_hgb_blocks_dict(X_prem, htr, res_prem_cal[tr], B.BLOCKS6, iter_scale=iter_scale, seed=31, sample_weight=sw_tok),
        "pred_prem_cal_q65": _fit_hgb_blocks_dict(X_prem, htr, res_prem_cal[tr], WIDE_SPLIT, loss="quantile", quantile=0.65, iter_scale=iter_scale, seed=32, sample_weight=sw_tok),
        "pred_z07_cal_wide": _fit_hgb_blocks_dict(X_prem, htr, res_z07_cal[tr], WIDE_SPLIT, iter_scale=iter_scale, seed=40, sample_weight=sw_tok),
        "pred_z07_cal_blk6": _fit_hgb_blocks_dict(X_prem, htr, res_z07_cal[tr], B.BLOCKS6, iter_scale=iter_scale, seed=41, sample_weight=sw_tok),
        "pred_z07_cal_q65": _fit_hgb_blocks_dict(X_prem, htr, res_z07_cal[tr], WIDE_SPLIT, loss="quantile", quantile=0.65, iter_scale=iter_scale, seed=42, sample_weight=sw_tok),
        "pred_z07_sim_wide": _fit_hgb_blocks_dict(X_prem, htr, res_z07_sim[tr], WIDE_SPLIT, iter_scale=iter_scale, seed=43, sample_weight=sw_tok),
        "pred_z07_sim_blk6": _fit_hgb_blocks_dict(X_prem, htr, res_z07_sim[tr], B.BLOCKS6, iter_scale=iter_scale, seed=44, sample_weight=sw_tok),
        "pred_z07_sim_q65": _fit_hgb_blocks_dict(X_prem, htr, res_z07_sim[tr], WIDE_SPLIT, loss="quantile", quantile=0.65, iter_scale=iter_scale, seed=45, sample_weight=sw_tok),
    }

    lgb_models = {
        "q60": _fit_tokyo_lgb_dict(X_tok, htr, res_tok_cal[tr], PTV4.BLOCKS_PHYSICAL, objective="quantile", alpha=0.60, seed=101, sample_weight=sw_tok),
        "q65": _fit_tokyo_lgb_dict(X_tok, htr, res_tok_cal[tr], PTV4.BLOCKS_PHYSICAL, objective="quantile", alpha=0.65, seed=102, sample_weight=sw_tok),
        "sim_q65": _fit_tokyo_lgb_dict(X_tok, htr, res_tok_sim[tr], PTV4.BLOCKS_PHYSICAL, objective="quantile", alpha=0.65, seed=103, sample_weight=sw_tok),
        "l1": _fit_tokyo_lgb_dict(X_tok, htr, res_tok_cal[tr], PTV4.BLOCKS_PHYSICAL, objective="mae", alpha=0.50, seed=104, sample_weight=sw_tok),
    }

    cat_sol5_model = train_catboost_price(X_cat_tok, res_tok_cal[tr], seed=201, sample_weight=sw_tok)

    tokyo_models = {
        "hgb_models": hgb_models,
        "lgb_models": lgb_models,
        "cat_sol5_model": cat_sol5_model,
        "cat_tok_feats": cat_tok_feats,
        "w_cat_sol5": 0.35,
        "tok_feats": tok_feats,
        "prem_feats": prem_feats,
        "wq": wq,
        "wa": wa,
        "w_lgb_day": w_lgb_day,
        "w_lgb_night": w_lgb_night,
        "iter_scale": iter_scale,
        "n_train": int(tr.sum()),
        "trained_at": ref_day.strftime("%Y-%m-%d"),
        "recency_weighted": True,
        "train_max_dt": str(t[tr].max()),
        "version": "v5_tokyo_grand_ensemble_solar5_cat",
    }
    out_tokyo = MODELS_DIR / "tokyo_day1_v4_models.joblib"
    joblib.dump(tokyo_models, out_tokyo, compress=3)
    print(f"[完了] 東京 Grand Ensemble v5 モデル保存: {out_tokyo.stat().st_size / (1024*1024):.2f} MB ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-8area", action="store_true", help="8エリアモデルのみ再学習・保存する")
    args = ap.parse_args()
    export_8area_models()
    if not args.only_8area:
        export_tokyo_models()
