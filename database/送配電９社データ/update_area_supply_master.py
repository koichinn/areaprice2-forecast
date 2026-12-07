#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""area_supply_master.csv / parquet 現行化専用。
1. fetch_9area_supply_demand_v4_6.py で最新CSVを取得（従来どおり）
2. 【追加】正式実績の再取得（直近 --lookback-days 日 + 当月/前月）
     - 北海道: fetch_hokkaido_official_supply_demand.py
     - 北陸  : fetch_hokuriku_official_supply_demand.py
     - 四国  : fetch_shikoku_official_supply_demand.py
     - 東京/関西/中国/九州: 月次CSVを v4_6 で --overwrite 再取得（月途中の古いCSVが残らないようにする）
     - 東北  : 日次CSVを直近日分 --overwrite 再取得
3. normalize_9area_v4_13.py でCSV/Parquetを再生成
4. 9エリア・行数・鮮度・CSV/Parquet整合性を検証 + 【追加】直近の欠損スロット検査
鮮度ルール:
- 中部: 月次更新。月初の猶予期間中は前々月末、それ以降は前月末までを必須とする。
- 北海道: 既定4日以内 / 四国: 既定3日以内 / その他: 既定3日以内（従来は 14/14/7 日で、数日の停止に気づけなかった）。
- 欠損スロット: 直近 --gap-window-days 日の窓で、エリア別の欠損(30分)が --gap-tolerance-slots を超えたら警告
  (--fail-on-gaps 指定時はエラー終了)。
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path
import pandas as pd

EXPECTED_AREAS = {
    "hokkaido", "tohoku", "tokyo", "chubu", "hokuriku",
    "kansai", "chugoku", "shikoku", "kyushu",
}
DEFAULT_STALE_DAYS = 3
AREA_STALE_DAYS = {"hokkaido": 4, "shikoku": 3}
MIN_ROWS_PER_AREA = 5000
MONTHLY_FETCH_AREAS = ("tokyo", "kansai", "chugoku", "kyushu")


def run_step(name: str, cmd: list[str], cwd: Path) -> dict:
    print("\n> " + subprocess.list2cmdline(cmd), flush=True)
    cp = subprocess.run(cmd, cwd=cwd)
    return {"name": name, "returncode": cp.returncode}


def month_list(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append(f"{y:04d}{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def build_official_plan(base: Path, registry: Path, ref: pd.Timestamp, lookback: int,
                        areas: list[str] | None, timeout: int, hokkaido_daily_days: int = 3) -> list[tuple[str, Path, list[str]]]:
    """正式実績の再取得計画 [(名前, スクリプト, 引数)]。"""
    want = (lambda a: True) if not areas else (lambda a: a in areas)
    start = ref - pd.Timedelta(days=lookback)
    months = month_list(start, ref)
    fetch_py = base / "fetch_9area_supply_demand_v4_6.py"
    plan: list[tuple[str, Path, list[str]]] = []
    if want("hokkaido"):
        plan.append(("official_hokkaido", base / "fetch_hokkaido_official_supply_demand.py",
                     ["--start-date", start.strftime("%Y-%m-%d"), "--end-date", ref.strftime("%Y-%m-%d"), "--overwrite"]))
    if want("chubu"):
        fy = ref.year if ref.month >= 4 else ref.year - 1
        plan.append(("official_chubu", base / "fetch_chubu_official_supply_demand.py", ["--fiscal-year", str(fy), "--overwrite"]))
    if want("hokuriku"):
        plan.append(("official_hokuriku", base / "fetch_hokuriku_official_supply_demand.py",
                     ["--start", months[0], "--end", months[-1], "--overwrite"]))
    if want("shikoku"):
        plan.append(("official_shikoku", base / "fetch_shikoku_official_supply_demand.py",
                     ["--start", months[0], "--end", months[-1], "--overwrite", "--timeout", str(timeout)]))
    monthly = [a for a in MONTHLY_FETCH_AREAS if want(a)]
    if monthly:
        for ym in months:
            plan.append((f"monthly_{ym}", fetch_py,
                         ["--registry", str(registry), "--date", f"{ym[:4]}-{ym[4:]}-01", "--areas", *monthly,
                          "--output", "raw_9area", "--overwrite", "--timeout", str(timeout)]))
    if want("tohoku"):
        for d in pd.date_range(start, ref):
            plan.append((f"tohoku_{d:%Y%m%d}", fetch_py,
                         ["--registry", str(registry), "--date", d.strftime("%Y-%m-%d"), "--areas", "tohoku",
                          "--output", "raw_9area", "--overwrite", "--timeout", str(timeout)]))
    if want("hokkaido") and hokkaido_daily_days > 0:
        for d in pd.date_range(ref - pd.Timedelta(days=hokkaido_daily_days - 1), ref):
            plan.append((f"hokkaido_daily_{d:%Y%m%d}", fetch_py,
                         ["--registry", str(registry), "--date", d.strftime("%Y-%m-%d"), "--areas", "hokkaido",
                          "--output", "raw_9area", "--overwrite", "--timeout", str(timeout)]))
    return plan


def run_official_plan(plan, base: Path) -> list[dict]:
    results = []
    for name, script, extra in plan:
        if not script.is_file():
            print(f"WARNING: {script.name} が見つからないため {name} をスキップします", file=sys.stderr, flush=True)
            results.append({"name": name, "script": script.name, "returncode": None, "status": "SKIPPED_MISSING"})
            continue
        step = run_step(name, [sys.executable, str(script), *extra], base)
        step["script"] = script.name
        step["status"] = "OK" if step["returncode"] == 0 else "FAILED"
        if step["returncode"] != 0:
            print(f"WARNING: {name} が失敗しました(returncode={step['returncode']})。未公開日の可能性があるため続行します。",
                  file=sys.stderr, flush=True)
        results.append(step)
    return results


def check_gaps(df: pd.DataFrame, reference_date: pd.Timestamp, window_days: int, tolerance: int) -> tuple[dict, dict]:
    """エリア別に、直近window_days日の30分欠損を検査する。"""
    detail: dict = {}
    warnings: dict = {}
    lo_ref = reference_date - pd.Timedelta(days=window_days)
    for area, g in df.groupby("area"):
        t = pd.DatetimeIndex(pd.unique(g["datetime"])).sort_values()
        t = t[t >= lo_ref]
        if len(t) == 0:
            continue
        full = pd.date_range(t.min(), t.max(), freq="30min")
        miss = full.difference(t)
        ranges = []
        if len(miss):
            s = p = miss[0]
            for x in miss[1:]:
                if x - p > pd.Timedelta(minutes=30):
                    ranges.append((s, p)); s = x
                p = x
            ranges.append((s, p))
        top = sorted(ranges, key=lambda r: -((r[1] - r[0]) / pd.Timedelta(minutes=30)))[:5]
        info = {
            "window_from": str(t.min()), "window_to": str(t.max()), "missing_slots": int(len(miss)),
            "ranges": len(ranges),
            "largest": [{"from": str(a), "to": str(b), "slots": int((b - a) / pd.Timedelta(minutes=30)) + 1} for a, b in top],
        }
        detail[str(area)] = info
        if len(miss) > tolerance:
            warnings[str(area)] = info
    return detail, warnings


def validate_freshness(
    ranges: pd.DataFrame,
    reference_date: pd.Timestamp,
    daily_stale_days: int,
    hokkaido_stale_days: int,
    shikoku_stale_days: int,
    monthly_grace_days: int,
) -> dict:
    if daily_stale_days < 0 or hokkaido_stale_days < 0 or shikoku_stale_days < 0:
        raise ValueError("鮮度日数は0以上で指定してください")
    if not 0 <= monthly_grace_days <= 31:
        raise ValueError("--chubu-monthly-grace-days は0～31で指定してください")
    reference_date = reference_date.normalize()
    limits = dict(AREA_STALE_DAYS)
    limits.update({
        "hokkaido": hokkaido_stale_days,
        "shikoku": shikoku_stale_days,
    })
    stale: dict = {}
    details: dict = {}
    for area in sorted(EXPECTED_AREAS):
        latest = pd.Timestamp(ranges.loc[area, "max"]).normalize()
        if latest > reference_date:
            stale[area] = {
                "mode": "future_date_error",
                "latest": str(latest.date()),
                "reference": str(reference_date.date()),
            }
            continue
        if area == "chubu":
            current_month_start = reference_date.replace(day=1)
            previous_month_end = current_month_start - pd.Timedelta(days=1)
            two_months_ago_end = previous_month_end.replace(day=1) - pd.Timedelta(days=1)
            required_end = (
                two_months_ago_end
                if reference_date.day <= monthly_grace_days
                else previous_month_end
            )
            ok = latest >= required_end
            details[area] = {
                "mode": "monthly",
                "latest": str(latest.date()),
                "required_end": str(required_end.date()),
                "grace_days": monthly_grace_days,
                "status": "OK" if ok else "STALE",
            }
            if not ok:
                stale[area] = details[area]
        else:
            limit = limits.get(area, daily_stale_days)
            age_days = int((reference_date - latest).days)
            ok = age_days <= limit
            details[area] = {
                "mode": "daily",
                "latest": str(latest.date()),
                "age_days": age_days,
                "limit_days": limit,
                "status": "OK" if ok else "STALE",
            }
            if not ok:
                stale[area] = details[area]
    if stale:
        raise RuntimeError(
            "エリア別データ鮮度不足: " + json.dumps(stale, ensure_ascii=False)
        )
    return details


def auto_lookback(report_path: Path, base_days: int, cap: int = 45, margin: int = 3) -> int:
    """前回実行からの空白日数に合わせて遡及日数を延ばす（不定期実行でも取り漏れを減らす）。"""
    try:
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        if prev.get("status") == "DRY_RUN_SUCCESS":
            return base_days
        t = datetime.fromisoformat(prev.get("finished_at") or prev["created_at"])
        gap = (datetime.now(t.tzinfo) - t).days
    except Exception:
        return base_days
    days = min(cap, max(base_days, gap + margin))
    if days != base_days:
        print(f"前回実行から{gap}日経過のため、遡及日数を{base_days}→{days}日に延長します", flush=True)
    return days
def main() -> int:
    base = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="area_supply_master CSV/Parquet現行化")
    ap.add_argument("--date", default=date.today().isoformat(), help="取得日兼鮮度判定基準日 YYYY-MM-DD")
    ap.add_argument("--registry", type=Path, default=base / "source_registry_v4_2.json")
    ap.add_argument("--areas", nargs="*")
    ap.add_argument("--overwrite-fetch", action="store_true")
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--fetch-dry-run", action="store_true")
    ap.add_argument("--skip-official", action="store_true", help="正式実績の再取得(追加分)を行わない")
    ap.add_argument("--lookback-days", type=int, default=10, help="正式実績を取り直す遡及日数（既定10）")
    ap.add_argument("--no-auto-lookback", action="store_true", help="前回実行からの空白日数による遡及日数の自動延長を行わない")
    ap.add_argument("--hokkaido-daily-days", type=int, default=2,
                    help="北海道の日別CSVを取り直す日数(当日を含む。既定3)")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--daily-stale-days", type=int, default=DEFAULT_STALE_DAYS,
                    help="中部・北海道・四国以外の日次エリアの許容遅延日数（既定3）")
    ap.add_argument("--hokkaido-stale-days", type=int, default=AREA_STALE_DAYS["hokkaido"],
                    help="北海道の許容遅延日数（既定4）")
    ap.add_argument("--shikoku-stale-days", type=int, default=AREA_STALE_DAYS["shikoku"],
                    help="四国の許容遅延日数（既定3）")
    ap.add_argument("--chubu-monthly-grace-days", type=int, default=10,
                    help="中部月次データの月初猶予日数（既定10）")
    ap.add_argument("--gap-window-days", type=int, default=45, help="欠損スロット検査の窓（既定45日）")
    ap.add_argument("--gap-tolerance-slots", type=int, default=6, help="エリア別の許容欠損スロット数（既定6=3時間）")
    ap.add_argument("--fail-on-gaps", action="store_true", help="欠損が許容を超えたらエラー終了にする")
    args = ap.parse_args()
    fetch_py = base / "fetch_9area_supply_demand_v4_6.py"
    normalize_py = base / "normalize_9area_v4_13.py"
    csv_path = base / "raw_9area" / "area_supply_master_v2.csv"
    parquet_path = base / "raw_9area" / "area_supply_master_v2.parquet"
    report_path = base / "update_area_supply_master_report.json"
    if not args.no_auto_lookback:
        args.lookback_days = auto_lookback(report_path, args.lookback_days)
    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "registry": str(args.registry.resolve()),
        "steps": [],
        "status": "STARTED",
    }
    try:
        reference_date = pd.Timestamp(datetime.strptime(args.date, "%Y-%m-%d")).normalize()
        required = [normalize_py] if args.skip_fetch else [fetch_py, normalize_py, args.registry]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError("必要ファイルがありません: " + ", ".join(missing))
        if not args.skip_fetch:
            cmd = [sys.executable, str(fetch_py), "--registry", str(args.registry.resolve()),
                   "--date", args.date, "--output", "raw_9area", "--timeout", str(args.timeout)]
            if args.areas:
                cmd += ["--areas", *args.areas]
            if args.overwrite_fetch:
                cmd.append("--overwrite")
            if args.fetch_dry_run:
                cmd.append("--dry-run")
            step = run_step("fetch", cmd, base)
            report["steps"].append(step)
            if step["returncode"] != 0:
                raise RuntimeError("fetch処理が失敗しました")
            if not args.skip_official:
                plan = build_official_plan(base, args.registry.resolve(), reference_date,
                                           args.lookback_days, args.areas, args.timeout,
                                           args.hokkaido_daily_days)
                if args.fetch_dry_run:
                    print("\n[dry-run] 正式実績の再取得計画（実行はしません）:")
                    for name, script, extra in plan:
                        print(f"  {name}: {script.name} {subprocess.list2cmdline(extra)}")
                else:
                    report["official_steps"] = run_official_plan(plan, base)
            if args.fetch_dry_run:
                report["status"] = "DRY_RUN_SUCCESS"
                return 0
        step = run_step("normalize", [sys.executable, str(normalize_py)], base)
        report["steps"].append(step)
        if step["returncode"] != 0:
            raise RuntimeError("normalize処理が失敗しました")
        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV出力がありません: {csv_path}")
        print(f"\nParquet検証: {parquet_path}", flush=True)
        df = pd.read_csv(csv_path, encoding="utf-8-sig", parse_dates=["datetime"])
        required_cols = {"datetime", "area", "demand"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"CSV列不足: {sorted(missing_cols)}")
        if df.empty:
            raise ValueError("area_supply_master_v2.csv が0行です")
        if df["datetime"].isna().any():
            raise ValueError(f"datetime変換不能行があります: {int(df['datetime'].isna().sum())}行")
        actual_areas = set(df["area"].dropna().astype(str).unique())
        missing_areas = sorted(EXPECTED_AREAS - actual_areas)
        unexpected_areas = sorted(actual_areas - EXPECTED_AREAS)
        if missing_areas or unexpected_areas:
            raise RuntimeError(f"9エリア検証失敗: missing={missing_areas}, unexpected={unexpected_areas}")
        counts_by_area = df["area"].value_counts().to_dict()
        too_small = {k: int(counts_by_area.get(k, 0)) for k in sorted(EXPECTED_AREAS)
                     if int(counts_by_area.get(k, 0)) < MIN_ROWS_PER_AREA}
        if too_small:
            raise RuntimeError(f"エリア別行数不足（最低{MIN_ROWS_PER_AREA:,}行）: {too_small}")
        ranges = df.groupby("area")["datetime"].agg(["min", "max", "count"])
        freshness = validate_freshness(
            ranges=ranges,
            reference_date=reference_date,
            daily_stale_days=args.daily_stale_days,
            hokkaido_stale_days=args.hokkaido_stale_days,
            shikoku_stale_days=args.shikoku_stale_days,
            monthly_grace_days=args.chubu_monthly_grace_days,
        )
        print("9エリア・行数・鮮度検証OK")
        print(ranges.to_string())
        print(json.dumps(freshness, ensure_ascii=False, indent=2))
        gaps, gap_warnings = check_gaps(df, reference_date, args.gap_window_days, args.gap_tolerance_slots)
        report["gaps"] = gaps
        report["gap_warnings"] = gap_warnings
        if gap_warnings:
            print(f"\nWARNING: 直近{args.gap_window_days}日に欠損スロットが許容({args.gap_tolerance_slots})を超えたエリアがあります:",
                  file=sys.stderr)
            for a, info in gap_warnings.items():
                big = info["largest"][0]
                print(f"  {a}: 欠損{info['missing_slots']}スロット / 最大 {big['from']} ~ {big['to']} ({big['slots']})",
                      file=sys.stderr)
            if args.fail_on_gaps:
                raise RuntimeError("欠損スロットが許容を超えています: " + ", ".join(sorted(gap_warnings)))
        else:
            print("欠損スロット検査OK")
        # normalize_9area_v4_13.py が作成したParquetを、検証済みCSVから再作成する。
        df.to_parquet(parquet_path, index=False)
        check = pd.read_parquet(parquet_path, columns=["datetime", "area", "demand"])
        if len(check) != len(df):
            raise RuntimeError(f"CSV/Parquet行数不一致: csv={len(df)}, parquet={len(check)}")
        counts = df["area"].value_counts(dropna=False).sort_index().to_dict()
        report.update({
            "status": "SUCCESS",
            "freshness_reference_date": str(reference_date.date()),
            "freshness": freshness,
            "csv": {"path": str(csv_path), "bytes": csv_path.stat().st_size, "rows": len(df)},
            "parquet": {
                "path": str(parquet_path), "bytes": parquet_path.stat().st_size, "rows": len(check),
                "compression_ratio_vs_csv": round(parquet_path.stat().st_size / csv_path.stat().st_size, 4),
            },
            "min_datetime": str(df["datetime"].min()),
            "max_datetime": str(df["datetime"].max()),
            "counts_by_area": counts,
        })
        print(f"OK: {csv_path} rows={len(df):,}")
        print(f"OK: {parquet_path} rows={len(check):,} bytes={parquet_path.stat().st_size:,}")
        return 0
    except Exception as exc:
        report["status"] = "FAILED"
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"\nERROR: {report['error']}", file=sys.stderr)
        return 1
    finally:
        report["finished_at"] = datetime.now().astimezone().isoformat()
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"report: {report_path}")


if __name__ == "__main__":
    raise SystemExit(main())
