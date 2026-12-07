#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""システムDAY1: 専用予測(OCCTO入り/なし)と既存の直接予測を、JEPXの実績と同じ条件で比較する(読み取りのみ)。
 条件: 予測は「対象日の前日11:00(JEPX約定)までに作られたものだけ」。同じ対象コマに複数あれば最新を採用。
 比較: 専用予測 / 既存の直接予測(DAY1) / 前日と同じ価格(lag1d) の3つ。両方の予測がそろったコマだけで比べる。
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path(r"P:\エリアプライス2\予測")
NEW = OUT / "forecast_system_day1_occto_history.csv"
OLD = Path(r"P:\エリアプライス2\web\forecast_day1_to_day7_history.csv")
JEPX = Path(r"P:\エリアプライス2\database\JPEXデータ\data\jepx_spot_summary_master.csv")
RES = OUT / "system_day1_compare_daily.csv"
def rd(p):
    for e in ("utf-8-sig", "cp932"):
        try: return pd.read_csv(p, encoding=e, low_memory=False)
        except UnicodeDecodeError: pass
def jst(s):
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
def pick(d, created, tcol, pcol):
    d = d.assign(t=pd.to_datetime(d[tcol], errors="coerce"), c=jst(d[created]), p=pd.to_numeric(d[pcol], errors="coerce")).dropna(subset=["t", "c", "p"])
    d = d[d["c"] <= d["t"].dt.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=11)]
    return d.sort_values("c").drop_duplicates("t", keep="last")
def main():
    if not NEW.is_file() or not OLD.is_file(): print("INFO 比較対象履歴が無いため実績比較をスキップします"); return 0
    j = rd(JEPX); j["dt"] = pd.to_datetime(j["受渡日"]) + pd.to_timedelta((pd.to_numeric(j["時刻コード"]) - 1) * 30, unit="m")
    act = j.drop_duplicates("dt").set_index("dt")["システムプライス(円/kWh)"].pipe(pd.to_numeric, errors="coerce")
    new = rd(NEW); old = rd(OLD)
    n = pick(new, "forecast_created_at", "target_datetime", "predicted_system_price_yen_kwh")[["t", "p", "c"]].rename(columns={"p": "new", "c": "created_new"})
    n = n.merge(new.assign(t=pd.to_datetime(new["target_datetime"]))[["t", "model_used"]].drop_duplicates("t", keep="last"), on="t", how="left")
    cc = [c for c in old.columns if "created" in c.lower()][0]; ar = old[old["area"].astype(str).str.lower() == "system"]
    if "day" in ar.columns: ar = ar[pd.to_numeric(ar["day"], errors="coerce") == 1]
    elif "forecast_origin_date" in ar.columns: ar = ar[pd.to_datetime(ar["target_datetime"]).dt.normalize() == pd.to_datetime(ar["forecast_origin_date"])]
    if "predicted_price_direct_yen_kwh" in ar.columns:  # 置き換え後の履歴: 元の直接予測は専用の列に残っている
        ar = ar.assign(predicted_price_yen_kwh=pd.to_numeric(ar["predicted_price_direct_yen_kwh"], errors="coerce").fillna(pd.to_numeric(ar["predicted_price_yen_kwh"], errors="coerce")))
        if "system_day1_model" in ar.columns: ar = ar[ar["system_day1_model"].isna() | ar["predicted_price_direct_yen_kwh"].notna()]
    o = pick(ar, cc, "target_datetime", "predicted_price_yen_kwh")[["t", "p"]].rename(columns={"p": "old"})
    print(f"専用予測(約定前に作成): {len(n):,}コマ  既存の直接予測(DAY1): {len(o):,}コマ  実績: 〜{act.dropna().index.max()}")
    m = n.merge(o, on="t", how="outer").sort_values("t"); m["actual"] = act.reindex(m["t"]).to_numpy(); m["lag1"] = act.reindex(m["t"] - pd.Timedelta(days=1)).to_numpy()
    both = m.dropna(subset=["new", "old", "actual"])
    if both.empty:
        first = m["t"].min(); print(f"両方の予測と実績がそろったコマがまだありません。最初の対象日 {first.date() if pd.notna(first) else '-'} の実績は、{(first.normalize() - pd.Timedelta(days=1)).date() if pd.notna(first) else '-'} の11:00に確定します。")
        return 0
    e = lambda c: (both[c] - both["actual"])
    both = both.assign(date=both["t"].dt.date, e_new=e("new"), e_old=e("old"), e_lag=e("lag1"))
    g = both.groupby("date").agg(コマ=("t", "size"), MAE_専用=("e_new", lambda x: x.abs().mean()), MAE_既存=("e_old", lambda x: x.abs().mean()),
                                MAE_前日=("e_lag", lambda x: x.abs().mean()), bias_専用=("e_new", "mean"), bias_既存=("e_old", "mean"), モデル=("model_used", lambda x: "/".join(sorted(set(x.dropna().astype(str))))))
    g.round(3).to_csv(RES, encoding="utf-8-sig"); print(g.round(2).tail(14).to_string())
    print(f"== 全体({both['date'].nunique()}日 {len(both):,}コマ) MAE: 専用={both['e_new'].abs().mean():.3f} 既存={both['e_old'].abs().mean():.3f} 前日={both['e_lag'].abs().mean():.3f}  bias: 専用={both['e_new'].mean():.2f} 既存={both['e_old'].mean():.2f}")
    print(f"専用が既存より良い日: {int((g['MAE_専用'] < g['MAE_既存']).sum())}/{len(g)}日")
    for k, x in both.groupby("model_used"): print(f"  {k}: {x['date'].nunique()}日 MAE専用={x['e_new'].abs().mean():.3f} 既存={x['e_old'].abs().mean():.3f}")
    print("出力:", RES); return 0
if __name__ == "__main__": sys.exit(main())
