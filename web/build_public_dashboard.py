# -*- coding: utf-8 -*-
"""
公開専用ダッシュボード (web/public_dashboard/index.html) を生成する。

- 7日間の確定実績＋事前予測（forecast_created_at の JST 日付 < target_date の最新）
- 確定最終日の翌日（D+1）の予測線のみ（実績なし）
- 上記8日分のみを最小JSON形式で埋め込み、静的HTMLとして出力する
- ローカル（forecast_day1_to_day7_accuracy.csv あり）と CI（GitHub履歴 + JEPX取得）の両方で動作
"""

from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
ACCURACY_CSV = WEB / "forecast_day1_to_day7_accuracy.csv"
LATEST_FORECAST_CSV = ROOT / "予測" / "forecast_day1_to_day7_latest.csv"
MASTER_JEPX_CSV = ROOT / "database" / "JPEXデータ" / "data" / "jepx_spot_summary_master.csv"
TEMPLATE = WEB / "public_dashboard_template.html"
OUT_DIR = WEB / "public_dashboard"
OUTPUT = OUT_DIR / "index.html"

JST = timezone(timedelta(hours=9))
AREA_ORDER = [
    "system", "hokkaido", "tohoku", "tokyo", "chubu",
    "hokuriku", "kansai", "chugoku", "shikoku", "kyushu",
]
JEPX_AREA_MAP = {
    "system": "システムプライス",
    "hokkaido": "エリアプライス北海道",
    "tohoku": "エリアプライス東北",
    "tokyo": "エリアプライス東京",
    "chubu": "エリアプライス中部",
    "hokuriku": "エリアプライス北陸",
    "kansai": "エリアプライス関西",
    "chugoku": "エリアプライス中国",
    "shikoku": "エリアプライス四国",
    "kyushu": "エリアプライス九州",
}
KEYS = ["target_date", "slot", "area"]


def read_csv_auto(path: Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8-sig", "cp932", "utf-8"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError as exc:
            last = exc
    raise RuntimeError(f"文字コードを判定できません: {path}") from last


def normalize_forecast_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "target_date" not in out.columns or "slot" not in out.columns:
        dt = pd.to_datetime(out["target_datetime"], errors="coerce")
        out["target_date"] = dt.dt.strftime("%Y-%m-%d")
        out["slot"] = dt.dt.hour * 2 + (dt.dt.minute >= 30).astype(int) + 1
    out["target_date"] = pd.to_datetime(out["target_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["slot"] = pd.to_numeric(out["slot"], errors="coerce")
    out["predicted_price_yen_kwh"] = pd.to_numeric(out["predicted_price_yen_kwh"], errors="coerce")
    out["_created_at"] = pd.to_datetime(out["forecast_created_at"], errors="coerce", utc=True, format="mixed")
    out["_created_date"] = (
        out["_created_at"].dt.tz_convert("Asia/Tokyo").dt.tz_localize(None).dt.normalize()
    )
    out["_target_dt"] = pd.to_datetime(out["target_date"], errors="coerce").dt.normalize()
    return out.dropna(subset=["target_date", "slot", "area"])


def download_jepx_actuals(fiscal_year: int) -> pd.DataFrame:
    q = urllib.parse.urlencode({"dir": "spot_summary", "file": f"spot_summary_{fiscal_year}.csv"}).encode()
    req = urllib.request.Request(
        f"https://www.jepx.jp/_download.php?timestamp={int(time.time() * 1000)}",
        data=q,
        headers={
            "Referer": "https://www.jepx.jp/electricpower/market-data/spot/",
            "User-Agent": "Mozilla/5.0",
        },
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw_bytes = resp.read()
    for enc in ("cp932", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, low_memory=False)
        except Exception:
            pass
    raise RuntimeError("JEPX CSV読込失敗")


def parse_jepx_actuals(raw: pd.DataFrame) -> pd.DataFrame:
    def pick(parts):
        return next((c for c in raw.columns if all(p in str(c).replace(" ", "") for p in parts)), None)

    dc = pick(["受渡日"]) or pick(["年月日"])
    sc = pick(["時刻コード"])
    if not dc or not sc:
        raise ValueError("JEPX列不足")
    frames = []
    for area, label in JEPX_AREA_MAP.items():
        col = pick([label, "円/kWh"])
        if col:
            frames.append(
                pd.DataFrame({
                    "target_date": pd.to_datetime(raw[dc], errors="coerce").dt.strftime("%Y-%m-%d"),
                    "slot": pd.to_numeric(raw[sc], errors="coerce"),
                    "area": area,
                    "actual_price_yen_kwh": pd.to_numeric(raw[col], errors="coerce"),
                })
            )
    return pd.concat(frames, ignore_index=True).dropna(subset=["target_date", "slot", "actual_price_yen_kwh"])


def fetch_recent_github_forecasts(max_commits: int = 40, lookback_days: int = 16) -> list[pd.DataFrame]:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    tok_file = ROOT / ".github_token.txt"
    if not tok and tok_file.exists():
        tok = tok_file.read_text(encoding="utf-8").strip()
    if not tok:
        return []

    repo = os.environ.get("GITHUB_REPOSITORY", "koichinn/areaprice2-forecast")
    headers = {"Authorization": f"token {tok}", "Accept": "application/vnd.github+json"}
    url = f"https://api.github.com/repos/{repo}/commits?path=%E4%BA%88%E6%B8%AC/forecast_day1_to_day7_latest.csv&per_page={max_commits}"
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            commits = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"WARN: GitHub commits fetch failed: {exc}")
        return []

    cutoff_utc = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    out = []
    for c in commits:
        sha = c.get("sha")
        if not sha:
            continue
        c_date_str = ((c.get("commit") or {}).get("committer") or {}).get("date")
        if c_date_str:
            try:
                c_dt = datetime.fromisoformat(c_date_str.replace("Z", "+00:00"))
                if c_dt < cutoff_utc:
                    break
            except Exception:
                pass
        raw_url = f"https://raw.githubusercontent.com/{repo}/{sha}/%E4%BA%88%E6%B8%AC/forecast_day1_to_day7_latest.csv"
        try:
            req2 = urllib.request.Request(raw_url, headers={"Authorization": f"token {tok}"})
            with urllib.request.urlopen(req2, timeout=20) as resp2:
                df = pd.read_csv(io.BytesIO(resp2.read()), encoding="utf-8-sig", low_memory=False)
                out.append(normalize_forecast_df(df))
        except Exception:
            continue
    return out


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(forecasts_df, actuals_df) を返す。"""
    forecast_parts = []
    actual_parts = []

    if ACCURACY_CSV.is_file():
        acc = read_csv_auto(ACCURACY_CSV)
        norm_acc = normalize_forecast_df(acc)
        # Keep only recent 20 days to keep memory small
        max_d = norm_acc["target_date"].max()
        if pd.notna(max_d):
            cutoff = (pd.to_datetime(max_d) - pd.Timedelta(days=25)).strftime("%Y-%m-%d")
            norm_acc = norm_acc[norm_acc["target_date"] >= cutoff]
        forecast_parts.append(norm_acc[norm_acc["predicted_price_yen_kwh"].notna()])
        if "actual_price_yen_kwh" in norm_acc.columns:
            act = norm_acc[norm_acc["actual_price_yen_kwh"].notna()][KEYS + ["actual_price_yen_kwh"]].copy()
            actual_parts.append(act)

    if LATEST_FORECAST_CSV.is_file():
        forecast_parts.append(normalize_forecast_df(read_csv_auto(LATEST_FORECAST_CSV)))

    if not ACCURACY_CSV.is_file():
        # CI / standalone mode: fetch recent GitHub forecast commits + JEPX actuals
        forecast_parts.extend(fetch_recent_github_forecasts(max_commits=40, lookback_days=16))
        now_jst = datetime.now(JST)
        fy = now_jst.year if now_jst.month >= 4 else now_jst.year - 1
        try:
            actual_parts.append(parse_jepx_actuals(download_jepx_actuals(fy)))
            print(f"Downloaded JEPX spot_summary_{fy}.csv")
        except Exception as exc:
            print(f"WARN: JEPX download failed ({exc}), trying master CSV")
            if MASTER_JEPX_CSV.is_file():
                actual_parts.append(parse_jepx_actuals(read_csv_auto(MASTER_JEPX_CSV)))

    if not actual_parts and MASTER_JEPX_CSV.is_file():
        actual_parts.append(parse_jepx_actuals(read_csv_auto(MASTER_JEPX_CSV)))

    if not forecast_parts or not actual_parts:
        raise RuntimeError("予測または実績データが見つかりません。")

    forecasts = pd.concat(forecast_parts, ignore_index=True)
    actuals = (
        pd.concat(actual_parts, ignore_index=True)
        .dropna(subset=["target_date", "slot", "actual_price_yen_kwh"])
        .drop_duplicates(KEYS, keep="last")
    )
    return forecasts, actuals


def build_payload(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> dict:
    confirmed_through = str(actuals["target_date"].max())
    confirmed_dt = pd.to_datetime(confirmed_through)
    confirmed_from = (confirmed_dt - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    tomorrow_dt = confirmed_dt + pd.Timedelta(days=1)
    tomorrow_date = tomorrow_dt.strftime("%Y-%m-%d")

    # 1) 確定7日間: 対象日より前に作成された最新予測
    eligible_7d = forecasts[
        forecasts["predicted_price_yen_kwh"].notna()
        & forecasts["_created_date"].notna()
        & (forecasts["_created_date"] < forecasts["_target_dt"])
        & (forecasts["target_date"] >= confirmed_from)
        & (forecasts["target_date"] <= confirmed_through)
    ].sort_values(KEYS + ["_created_at"]).drop_duplicates(KEYS, keep="last")

    # 2) 翌日 (D+1): 最新の予測のみ（実績なし）
    tomorrow_fc = forecasts[
        forecasts["predicted_price_yen_kwh"].notna()
        & (forecasts["target_date"] == tomorrow_date)
    ].sort_values(KEYS + ["_created_at"]).drop_duplicates(KEYS, keep="last")

    has_tomorrow = len(tomorrow_fc) > 0
    if not has_tomorrow:
        tomorrow_date = None

    act_7d = actuals[
        (actuals["target_date"] >= confirmed_from)
        & (actuals["target_date"] <= confirmed_through)
    ].copy()

    # Merge 7d forecast + actual
    merged_7d = pd.merge(
        act_7d[KEYS + ["actual_price_yen_kwh"]],
        eligible_7d[KEYS + ["predicted_price_yen_kwh"]],
        on=KEYS,
        how="outer",
    )

    if has_tomorrow:
        tom_rows = tomorrow_fc[KEYS + ["predicted_price_yen_kwh"]].copy()
        tom_rows["actual_price_yen_kwh"] = float("nan")
        combined = pd.concat([merged_7d, tom_rows], ignore_index=True)
    else:
        combined = merged_7d

    combined["slot"] = combined["slot"].astype(int)
    combined = combined.sort_values(["area", "target_date", "slot"])

    areas_payload = {}
    for area in AREA_ORDER:
        sub = combined[combined["area"] == area]
        if sub.empty:
            continue
        rows = []
        for _, r in sub.iterrows():
            pred = round(float(r["predicted_price_yen_kwh"]), 2) if pd.notna(r["predicted_price_yen_kwh"]) else None
            act = round(float(r["actual_price_yen_kwh"]), 2) if pd.notna(r["actual_price_yen_kwh"]) else None
            rows.append([str(r["target_date"]), int(r["slot"]), pred, act])
        areas_payload[area] = rows

    updated_at = datetime.now(JST).strftime("%Y-%m-%d %H:%M JST")
    return {
        "confirmedFrom": confirmed_from,
        "confirmedThrough": confirmed_through,
        "tomorrowDate": tomorrow_date,
        "updatedAt": updated_at,
        "areas": areas_payload,
    }


def main() -> None:
    if not TEMPLATE.is_file():
        raise FileNotFoundError(TEMPLATE)
    forecasts, actuals = load_data()
    payload = build_payload(forecasts, actuals)

    template = TEMPLATE.read_text(encoding="utf-8")
    if "__PAYLOAD__" not in template:
        raise RuntimeError("テンプレートに __PAYLOAD__ がありません")

    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = template.replace("__PAYLOAD__", payload_json)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8")
    (OUT_DIR / ".nojekyll").write_text("", encoding="utf-8")
    (OUT_DIR / "googlecc7e900e7aa18398.html").write_text(
        "google-site-verification: googlecc7e900e7aa18398.html\n",
        encoding="utf-8",
    )
    (OUT_DIR / "robots.txt").write_text(
        "User-agent: *\nAllow: /\nSitemap: https://jepx-spot-forecast.pages.dev/sitemap.xml\n",
        encoding="utf-8",
    )
    today_jst = datetime.now(JST).strftime("%Y-%m-%d")
    (OUT_DIR / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        "  <url>\n"
        "    <loc>https://jepx-spot-forecast.pages.dev/</loc>\n"
        f"    <lastmod>{today_jst}</lastmod>\n"
        "    <changefreq>daily</changefreq>\n"
        "    <priority>1.0</priority>\n"
        "  </url>\n"
        "</urlset>\n",
        encoding="utf-8",
    )

    size_kb = OUTPUT.stat().st_size / 1024.0
    print(
        f"SUCCESS output={OUTPUT} size={size_kb:.1f}KB "
        f"range={payload['confirmedFrom']}..{payload['confirmedThrough']} "
        f"tomorrow={payload['tomorrowDate']}"
    )


if __name__ == "__main__":
    main()
