"""9エリア天気予報（明日から8日間、30分形式）を毎回全置換。"""
from datetime import date, timedelta

import math
import os
import time
from pathlib import Path
import pandas as pd
import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TIMEZONE = "Asia/Tokyo"
SSL_VERIFY = os.getenv("WEATHER_SSL_VERIFY", "false").lower() in {"1","true","yes","on"}
if not SSL_VERIFY:
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

AREAS = {
    "hokkaido": ("sapporo", 43.0642, 141.3469),
    "tohoku": ("sendai", 38.2682, 140.8694),
    "tokyo": ("tokyo", 35.6812, 139.7671),
    "chubu": ("nagoya", 35.1815, 136.9066),
    "hokuriku": ("kanazawa", 36.5613, 136.6562),
    "kansai": ("osaka", 34.6937, 135.5023),
    "chugoku": ("hiroshima", 34.3853, 132.4553),
    "shikoku": ("takamatsu", 34.3401, 134.0434),
    "kyushu": ("fukuoka", 33.5902, 130.4017),
}
HOURLY = ["surface_pressure","pressure_msl","precipitation","temperature_2m",
          "dew_point_2m","relative_humidity_2m","wind_speed_10m",
          "sunshine_duration","cloud_cover"]
STATE = ["surface_pressure","pressure_msl","temperature_2m","dew_point_2m",
         "relative_humidity_2m","wind_speed_10m","cloud_cover"]
ACCUM = ["precipitation","sunshine_duration"]

def session_with_retry():
    retry = Retry(total=5, connect=5, read=5, status=5, backoff_factor=1.5,
                  status_forcelist=(429,500,502,503,504), allowed_methods=frozenset(["GET"]),
                  raise_on_status=False)
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"User-Agent":"jepx-weather-9area/2.0"})
    return s

def fetch_hourly(session, api_url, area, station, lat, lon, start_date, end_date):
    print(f"取得中: {area} ({station}) {start_date} ～ {end_date}")
    params = {"latitude":lat,"longitude":lon,"start_date":start_date,"end_date":end_date,
              "hourly":",".join(HOURLY),"timezone":TIMEZONE}
    r = session.get(api_url, params=params, timeout=(30,180), verify=SSL_VERIFY)
    if not r.ok:
        try: detail = r.json()
        except ValueError: detail = r.text[:1000]
        raise RuntimeError(f"{area}: HTTP {r.status_code}: {detail}")
    payload = r.json()
    if "hourly" not in payload or "time" not in payload["hourly"]:
        raise RuntimeError(f"{area}: hourlyデータなし")
    df = pd.DataFrame(payload["hourly"])
    df["datetime"] = pd.to_datetime(df.pop("time"), errors="coerce")
    df = df.dropna(subset=["datetime"]).set_index("datetime").sort_index()
    for c in HOURLY:
        if c not in df: df[c] = pd.NA
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[HOURLY]

def vapor_pressure(t):
    return pd.NA if pd.isna(t) else 6.112 * math.exp((17.67*t)/(t+243.5))

def to_30min(hourly, area, station, lat, lon, start_date, end_date):
    idx = pd.date_range(pd.Timestamp(start_date), pd.Timestamp(end_date)+pd.Timedelta(hours=23,minutes=30), freq="30min")
    out = pd.DataFrame(index=idx)
    for c in STATE:
        s = hourly[c].reindex(hourly.index.union(idx)).sort_index()
        out[c] = s.interpolate(method="time").reindex(idx).ffill().bfill()
    slots = idx.floor("h")
    for c in ACCUM:
        out[c] = hourly[c].reindex(slots).to_numpy()/2.0
    out.index.name="datetime"; out.reset_index(inplace=True)
    out.insert(1,"area",area); out.insert(2,"station",station)
    out.insert(3,"latitude",lat); out.insert(4,"longitude",lon)
    out.rename(columns={"surface_pressure":"local_pressure_hpa","pressure_msl":"sea_level_pressure_hpa",
        "precipitation":"precipitation_mm_30min","temperature_2m":"temperature_c",
        "dew_point_2m":"dew_point_c","relative_humidity_2m":"humidity_pct",
        "wind_speed_10m":"wind_speed_kmh","sunshine_duration":"sunshine_duration_seconds_30min",
        "cloud_cover":"cloud_cover_pct"}, inplace=True)
    out["vapor_pressure_hpa"] = out["dew_point_c"].apply(vapor_pressure)
    out["sunshine_duration_hours_30min"] = out["sunshine_duration_seconds_30min"]/3600
    out.drop(columns="sunshine_duration_seconds_30min", inplace=True)
    cols=["datetime","area","station","latitude","longitude","local_pressure_hpa","sea_level_pressure_hpa",
          "precipitation_mm_30min","temperature_c","dew_point_c","vapor_pressure_hpa","humidity_pct",
          "wind_speed_kmh","sunshine_duration_hours_30min","cloud_cover_pct"]
    out=out[cols]
    nums=out.select_dtypes(include="number").columns; out[nums]=out[nums].round(3)
    return out

def validate(df, start_date, end_date):
    if df.duplicated(["datetime","area"]).any(): raise RuntimeError("datetime, area に重複があります")
    expected=len(pd.date_range(pd.Timestamp(start_date),pd.Timestamp(end_date)+pd.Timedelta(hours=23,minutes=30),freq="30min"))
    bad=df.groupby("area").size(); bad=bad[bad!=expected]
    if len(bad): raise RuntimeError(f"30分コマ数不正: {bad.to_dict()}")

API_URL="https://api.open-meteo.com/v1/forecast"
OUTPUT=Path("data/weather_forecast_9area_30min.csv")
HIST_OUTPUT=Path("data/weather_history_9area_30min.csv")

def main():
    hist_start=(date.today()-timedelta(days=15)).isoformat()
    start_date=(date.today()+timedelta(days=1)).isoformat()
    end_date=(date.today()+timedelta(days=8)).isoformat()
    print(f"予報対象: {start_date} ～ {end_date}（8日間）＋直近履歴補完: {hist_start} ～ {date.today().isoformat()}")
    s=session_with_retry(); fut_frames=[]; hist_frames=[]
    try:
        for i,(area,(station,lat,lon)) in enumerate(AREAS.items()):
            hourly=fetch_hourly(s,API_URL,area,station,lat,lon,hist_start,end_date)
            full_30=to_30min(hourly,area,station,lat,lon,hist_start,end_date)
            fut_frames.append(full_30[full_30["datetime"]>=pd.Timestamp(start_date)].copy())
            hist_frames.append(full_30[full_30["datetime"]<pd.Timestamp(start_date)].copy())
            if i<8: time.sleep(1)
    finally: s.close()
    result=pd.concat(fut_frames,ignore_index=True); validate(result,start_date,end_date)
    result.sort_values(["datetime","area"],inplace=True)
    result["datetime"]=pd.to_datetime(result["datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(OUTPUT,index=False,encoding="utf-8-sig")
    print(f"保存完了: {OUTPUT} ({len(result):,}行)")

    # 直近15日〜当日分の気象を weather_history_9area_30min.csv へ欠損補完（既存確定実績は上書きしない）
    recent_h=pd.concat(hist_frames,ignore_index=True)
    recent_h["datetime"]=pd.to_datetime(recent_h["datetime"]).dt.floor("30min")
    if HIST_OUTPUT.is_file():
        old_h=pd.read_csv(HIST_OUTPUT,encoding="utf-8-sig",low_memory=False)
        old_h["datetime"]=pd.to_datetime(old_h["datetime"],errors="coerce").dt.floor("30min")
        old_h=old_h.dropna(subset=["datetime","area"])
        merged_h=pd.concat([old_h,recent_h[[c for c in recent_h.columns if c in old_h.columns]]],ignore_index=True)
        merged_h=merged_h.drop_duplicates(["datetime","area"],keep="first").sort_values(["datetime","area"])
        added=len(merged_h)-len(old_h)
        if added>0:
            merged_h["datetime"]=merged_h["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
            merged_h.to_csv(HIST_OUTPUT,index=False,encoding="utf-8-sig")
            print(f"履歴補完完了: {HIST_OUTPUT} (+{added:,}行, 最新={merged_h['datetime'].iloc[-1]})")
    print(f"保存完了: {OUTPUT} / {len(result):,}件")
if __name__=="__main__": main()
