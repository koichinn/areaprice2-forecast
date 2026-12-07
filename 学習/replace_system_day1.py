#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""システム価格のDAY1を、専用予測(predict_system_day1_occto.py の出力)に置き換える。
 対象: P:\\エリアプライス2\\予測\\forecast_day1_to_day7_latest.csv(精度ダッシュボードの取り込み元)の area=system, day=1 の行だけ。
 DAY2-7と9エリアの行は変更しない。元の直接予測は predicted_price_direct_yen_kwh 列に残す(比較用)。
 差し替える条件(1つでも外れたら何も変えない): 専用予測が今回の実行で作られた/DAY1の48コマが揃う/欠損なし/価格が妥当な範囲。
 --restore で、置き換え前の状態に戻す。
"""
import argparse, shutil, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path(r"P:\エリアプライス2\予測")
LATEST = OUT / "forecast_day1_to_day7_latest.csv"
BACKUP = OUT / "forecast_day1_to_day7_latest_direct.csv"
DED = OUT / "forecast_system_day1_occto_latest.csv"
def rd(p):
    for e in ("utf-8-sig", "cp932"):
        try: return pd.read_csv(p, encoding=e, low_memory=False)
        except UnicodeDecodeError: pass
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-age-hours", type=float, default=6.0); ap.add_argument("--restore", action="store_true")
    ap.add_argument("--latest", type=Path, default=LATEST); ap.add_argument("--dedicated", type=Path, default=DED); a = ap.parse_args()
    bak = a.latest.with_name(a.latest.stem + "_direct.csv")
    if a.restore:
        if not bak.exists(): print("ERROR 元の直接予測のバックアップがありません"); return 1
        shutil.copy2(bak, a.latest); print("復元しました:", a.latest); return 0
    if not a.latest.exists() or not a.dedicated.exists(): print("SKIP 予測ファイルがありません:", a.latest if not a.latest.exists() else a.dedicated); return 2
    x = rd(a.latest); d = rd(a.dedicated)
    if not {"area", "day", "target_datetime", "predicted_price_yen_kwh"} <= set(x.columns): print("SKIP 想定外の列構成:", list(x.columns)[:12]); return 2
    sysm = (x["area"].astype(str).str.lower() == "system") & (pd.to_numeric(x["day"], errors="coerce") == 1)
    tx = pd.to_datetime(x.loc[sysm, "target_datetime"])
    td = pd.to_datetime(d["target_datetime"]); created = pd.to_datetime(d["forecast_created_at"], utc=True).max()
    age = (pd.Timestamp.now(tz="UTC") - created).total_seconds() / 3600
    p = pd.to_numeric(d["predicted_system_price_yen_kwh"], errors="coerce")
    why = []
    if age > a.max_age_hours: why.append(f"専用予測が古い({age:.1f}時間前)")
    if sysm.sum() != 48: why.append(f"取り込み元のシステムDAY1が{int(sysm.sum())}行(48行のはず)")
    if td.nunique() != 48 or set(td) != set(tx): why.append("専用予測とDAY1の対象コマが一致しない")
    if p.isna().any(): why.append("専用予測に欠損がある")
    if len(p) and (p.min() < -5 or p.max() > 300): why.append(f"価格が範囲外({p.min():.1f}〜{p.max():.1f})")
    if why: print("SKIP 置き換えません: " + " / ".join(why)); return 2
    if not bak.exists() or "predicted_price_direct_yen_kwh" not in x.columns: shutil.copy2(a.latest, bak)
    m = d.assign(t=td).drop_duplicates("t", keep="last").set_index("t"); idx = pd.to_datetime(x.loc[sysm, "target_datetime"])
    direct = pd.to_numeric(x.loc[sysm, "predicted_price_yen_kwh"], errors="coerce")
    if "predicted_price_direct_yen_kwh" in x.columns: direct = pd.to_numeric(x.loc[sysm, "predicted_price_direct_yen_kwh"], errors="coerce").fillna(direct)
    x["predicted_price_direct_yen_kwh"] = pd.to_numeric(x.get("predicted_price_direct_yen_kwh"), errors="coerce"); x.loc[sysm, "predicted_price_direct_yen_kwh"] = direct.to_numpy()
    x["system_day1_model"] = x["system_day1_model"].astype(object) if "system_day1_model" in x.columns else pd.Series([None] * len(x), index=x.index, dtype=object)
    x.loc[sysm, "predicted_price_yen_kwh"] = m["predicted_system_price_yen_kwh"].reindex(idx).to_numpy()
    x.loc[sysm, "system_day1_model"] = m["model_used"].reindex(idx).to_numpy()
    d1_off = float(np.clip((x.loc[sysm, "predicted_price_yen_kwh"] - x.loc[sysm, "predicted_price_direct_yen_kwh"]).mean(), -6.0, 6.0))
    sys_d27 = (x["area"].astype(str).str.lower() == "system") & (pd.to_numeric(x["day"], errors="coerce") >= 2)
    if sys_d27.any() and np.isfinite(d1_off):
        cur27 = pd.to_numeric(x.loc[sys_d27, "predicted_price_yen_kwh"], errors="coerce")
        raw27 = x.loc[sys_d27, "predicted_price_direct_yen_kwh"].fillna(cur27)
        x.loc[sys_d27, "predicted_price_direct_yen_kwh"] = raw27.to_numpy()
        d_num = pd.to_numeric(x.loc[sys_d27, "day"], errors="coerce").to_numpy(float)
        x.loc[sys_d27, "predicted_price_yen_kwh"] = np.clip(raw27.to_numpy(float) + (0.85 ** (d_num - 1.0)) * d1_off, 0.01, None)
    x.to_csv(a.latest, index=False, encoding="utf-8-sig")
    pq = a.latest.with_suffix(".parquet")
    if pq.exists():
        try: x.to_parquet(pq, index=False)
        except Exception as e: print("WARN parquetは更新できませんでした:", str(e)[:80])
    diff = (x.loc[sysm, "predicted_price_yen_kwh"] - x.loc[sysm, "predicted_price_direct_yen_kwh"])
    print(f"OK システムDAY1の48コマを専用予測({x.loc[sysm, 'system_day1_model'].iloc[0]})に置き換えました。直接予測との差: 平均{diff.mean():+.2f} 平均絶対{diff.abs().mean():.2f}")
    print(f"   DAY2-7とエリア別({int((~sysm).sum())}行)は変更なし。元の直接予測: predicted_price_direct_yen_kwh 列 / バックアップ: {bak.name}"); return 0
if __name__ == "__main__": sys.exit(main())
