"""학습해 둔 모델로 서울 공공자전거 대여 수요를 터미널에서 계산한다.

실행:
    python bike_model.py   # 처음 한 번
    python bike_app.py

모르는 값은 skip(또는 그냥 Enter) 하면 된다.
시간은 3:10 처럼 분 단위로 넣는다.

기능은 세 가지다.
1. 지금 조건에서 한 시간 대여 수
2. 같은 날씨로 24시간을 돌려 보고 한산한 시간 추천
3. 비 또는 기온 변화가 수요를 얼마나 바꾸는지
"""

from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "bike_model.joblib"
DATA_PATH = ROOT / "data" / "SeoulBikeData.csv"

SEASON_MAP = {
    "봄": "Spring",
    "여름": "Summer",
    "가을": "Autumn",
    "겨울": "Winter",
}
SEASON_BY_MONTH = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
}
SEASON_KO = {
    "Spring": "봄",
    "Summer": "여름",
    "Autumn": "가을",
    "Winter": "겨울",
}
YES = {"예", "y", "yes", "네"}
NO = {"아니오", "아니요", "n", "no", "아니"}
SKIP = {"", "skip", "s", "모름", "넘어가기"}


def is_skip(text):
    return text.strip().lower() in SKIP or text.strip() in SKIP


def fmt_time(hour, minute):
    return f"{int(hour):02d}:{int(minute):02d}"


def load_bundle():
    if not MODEL_PATH.exists():
        raise SystemExit("모델 파일이 없습니다. 먼저 python bike_model.py 를 실행하세요.")
    bundle = joblib.load(MODEL_PATH)
    if "humidity_median" not in bundle or "temp_median" not in bundle:
        raw = pd.read_csv(DATA_PATH, encoding="latin1")
        raw.columns = [
            "date",
            "count",
            "hour",
            "temp",
            "humidity",
            "wind",
            "visibility",
            "dewpoint",
            "solar",
            "rainfall",
            "snowfall",
            "season",
            "holiday",
            "functioning",
        ]
        work = raw[raw["functioning"] == "Yes"].copy()
        hum = work.groupby(["season", "hour"])["humidity"].median().round(1).to_dict()
        temp = work.groupby(["season", "hour"])["temp"].median().round(1).to_dict()
        bundle["humidity_median"] = {f"{s}|{int(h)}": float(v) for (s, h), v in hum.items()}
        bundle["temp_median"] = {f"{s}|{int(h)}": float(v) for (s, h), v in temp.items()}
    return bundle


def parse_clock_text(text):
    """3, 3:10, 15시30분 -> (hour, minute). 분은 그대로 유지한다."""
    raw = text.strip().lower().replace(" ", "")
    raw = raw.replace("시", ":").replace("분", "")
    if raw.endswith(":"):
        raw = raw[:-1]

    if ":" in raw:
        left, right = raw.split(":", 1)
        if left == "" or not left.isdigit():
            raise ValueError("bad hour")
        hour = int(left)
        if right == "":
            minute = 0
        elif right.isdigit():
            minute = int(right)
        else:
            raise ValueError("bad minute")
    elif raw.isdigit():
        hour = int(raw)
        minute = 0
    else:
        raise ValueError("bad format")

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError("out of range")
    return hour, minute


def ask_time(default_hour=0, default_minute=0, optional=False):
    default_txt = fmt_time(default_hour, default_minute)
    hint = f"예: 3:10 / 15:45, 모르면 Enter/skip, 기본 {default_txt}"
    while True:
        text = input(f"시간 ({hint}): ").strip()
        if optional and is_skip(text):
            return default_hour, default_minute
        try:
            return parse_clock_text(text)
        except ValueError:
            print("  분 단위로 입력해 주세요. 예: 3:10, 15:45, 7시30분")


def ask_float(label, low, high, default=None, optional=False):
    hint = f"{low}~{high}"
    if optional:
        hint += ", 모르면 Enter/skip"
        if default is not None:
            hint += f", 기본 {default}"
    while True:
        text = input(f"{label} ({hint}): ").strip()
        if optional and is_skip(text):
            return default
        try:
            value = float(text)
        except ValueError:
            print("  숫자로 입력하거나 skip 해 주세요.")
            continue
        if low <= value <= high:
            return value
        print(f"  {low}에서 {high} 사이로 입력해 주세요.")


def ask_season(default_en):
    default_ko = SEASON_KO[default_en]
    while True:
        text = input(f"계절 (봄/여름/가을/겨울, 모르면 Enter/skip, 기본 {default_ko}): ").strip()
        if is_skip(text):
            return default_en, default_ko
        if text in SEASON_MAP:
            return SEASON_MAP[text], text
        print("  봄, 여름, 가을, 겨울 또는 skip 을 입력해 주세요.")


def ask_yes_no(label, default=False, optional=False):
    default_txt = "예" if default else "아니오"
    if optional:
        prompt = f"{label} (예/아니오, 모르면 Enter/skip, 기본 {default_txt}): "
    else:
        prompt = f"{label} (예/아니오): "
    while True:
        text = input(prompt).strip()
        if optional and is_skip(text):
            return default
        if text in YES:
            return True
        if text in NO:
            return False
        print("  예, 아니오, 또는 skip 을 입력해 주세요.")


def median_of(bundle, key_name, season, hour, fallback):
    table = bundle.get(key_name, {})
    return table.get(f"{season}|{int(hour)}", fallback)


def ask_weather(bundle, include_time):
    """알면 입력, 모르면 skip. 시간은 분 단위로 받는다."""
    now = datetime.now()
    default_season = SEASON_BY_MONTH[now.month]
    default_hour, default_minute = now.hour, now.minute
    default_weekend = 1 if now.weekday() >= 5 else 0

    print("모르는 항목은 Enter 또는 skip 을 누르면 됩니다.")
    print("시간은 3:10 처럼 분까지 적어 주세요.")

    if include_time:
        hour, minute = ask_time(default_hour, default_minute, optional=True)
    else:
        hour, minute = default_hour, default_minute

    season_en, season_ko = ask_season(default_season)
    default_temp = median_of(bundle, "temp_median", season_en, hour, 15.0)
    default_hum = median_of(bundle, "humidity_median", season_en, hour, 55.0)

    temp = ask_float("기온(℃)", -20, 45, default=default_temp, optional=True)
    humidity = ask_float("습도(%)", 0, 100, default=default_hum, optional=True)

    rainy = ask_yes_no("비가 오나요", default=False, optional=True)
    if rainy:
        rainfall = ask_float("강수량(mm)", 0, 100, default=3.0, optional=True)
    else:
        rainfall = 0.0

    if season_en == "Winter":
        snowy = ask_yes_no("눈이 오나요", default=False, optional=True)
        snowfall = 0.0
        if snowy:
            snowfall = ask_float("적설량(cm)", 0, 30, default=1.0, optional=True)
    else:
        snowfall = 0.0

    holiday = "Holiday" if ask_yes_no("공휴일인가요", default=False, optional=True) else "No Holiday"
    is_weekend = 1 if ask_yes_no("주말인가요", default=bool(default_weekend), optional=True) else 0

    return {
        "hour": hour,
        "minute": minute,
        "temp": temp,
        "humidity": humidity,
        "rainfall": rainfall,
        "snowfall": snowfall,
        "season": season_en,
        "season_ko": season_ko,
        "holiday": holiday,
        "is_weekend": is_weekend,
    }


def row_for_hour(weather, hour, bundle):
    key = f"{weather['season']}|{int(hour)}"
    solar = bundle["solar_median"].get(key, 0.0)
    row = {
        "hour": int(hour),
        "temp": weather["temp"],
        "humidity": weather["humidity"],
        "wind": bundle["wind_median"],
        "visibility": bundle["visibility_median"],
        "solar": solar,
        "rainfall": weather["rainfall"],
        "snowfall": weather["snowfall"],
        "is_weekend": weather["is_weekend"],
        "season": weather["season"],
        "holiday": weather["holiday"],
    }
    columns = bundle["num_features"] + bundle["cat_features"]
    return pd.DataFrame([row], columns=columns)


def predict_hourly(bundle, weather, hour):
    value = float(bundle["model"].predict(row_for_hour(weather, hour, bundle))[0])
    return max(0.0, value)


def predict_at(bundle, weather, hour=None, minute=None):
    """분 단위 시각의 예상 대여 수.

    원본 데이터는 1시간 단위라, 해당 시와 다음 시 예측을 분 비율로 섞는다.
    예: 3:10 -> 3시 예측 5/6 + 4시 예측 1/6
    """
    hour = weather["hour"] if hour is None else hour
    minute = weather["minute"] if minute is None else minute
    left = predict_hourly(bundle, weather, hour)
    right = predict_hourly(bundle, weather, (hour + 1) % 24)
    ratio = minute / 60.0
    value = left * (1.0 - ratio) + right * ratio
    return max(0, int(round(value)))


def show_filled(weather, time_label=None):
    if time_label is None:
        time_label = fmt_time(weather["hour"], weather["minute"])
    print(
        f"(사용 값: {weather['season_ko']}, {time_label}, "
        f"{weather['temp']}℃, 습도 {weather['humidity']}%, "
        f"강수 {weather['rainfall']}mm)"
    )


def feature_one(bundle):
    print("\n[기능 1] 이 시간에 자전거가 몇 대나 나갈지 계산합니다.")
    weather = ask_weather(bundle, include_time=True)
    show_filled(weather)
    count = predict_at(bundle, weather)
    mean_hint = 729
    if count >= mean_hint * 1.3:
        tone = "평균보다 꽤 많은 편이라, 대여소가 비어 있을 수 있습니다."
    elif count <= mean_hint * 0.5:
        tone = "평균보다 한참 적습니다. 자전거를 빌리기는 수월한 시간으로 보입니다."
    else:
        tone = "평균 전후입니다. 아주 붐비지는 않는 정도로 보면 됩니다."
    print(f"\n{fmt_time(weather['hour'], weather['minute'])} 예상 대여 수는 약 {count:,}대입니다. {tone}")
    print("(서울 전체 기준이며, 우리 동네 대여소 한 곳의 숫자는 아닙니다.)")


def feature_two(bundle):
    print("\n[기능 2] 날씨는 그대로 두고, 30분 간격으로 한산한 시간을 찾습니다.")
    weather = ask_weather(bundle, include_time=False)
    show_filled(weather, time_label="하루 전체")
    pairs = []
    for hour in range(24):
        for minute in (0, 30):
            pairs.append((hour, minute, predict_at(bundle, weather, hour, minute)))

    print("\n시간   예상 대수")
    for hour, minute, count in pairs:
        print(f"{fmt_time(hour, minute)}  {count:5d}대")

    quiet = sorted(pairs, key=lambda item: item[2])[:3]
    busy = sorted(pairs, key=lambda item: item[2], reverse=True)[:3]
    quiet_txt = ", ".join(f"{fmt_time(h, m)}({c}대)" for h, m, c in quiet)
    busy_txt = ", ".join(f"{fmt_time(h, m)}({c}대)" for h, m, c in busy)
    print(f"\n덜 붐비는 시간: {quiet_txt}")
    print(f"가장 붐비는 시간: {busy_txt}")
    best = quiet[0]
    worst = busy[0]
    print(
        f"빌리기만 하면 되면 {fmt_time(best[0], best[1])} 전후가 낫고, "
        f"사람이 많은 시간을 피하려면 {fmt_time(worst[0], worst[1])}은 피하는 편이 좋습니다."
    )


def feature_three(bundle):
    print("\n[기능 3] 같은 시간에 날씨만 바꿨을 때 수요가 얼마나 달라지는지 봅니다.")
    weather = ask_weather(bundle, include_time=True)
    show_filled(weather)
    base = predict_at(bundle, weather)

    rainy = dict(weather)
    rainy["rainfall"] = max(3.0, float(weather["rainfall"]))
    rainy["snowfall"] = 0.0
    rain_count = predict_at(bundle, rainy)

    colder = dict(weather)
    colder["temp"] = weather["temp"] - 5
    cold_count = predict_at(bundle, colder)

    def gap(new):
        diff = new - base
        if base == 0:
            return f"{new}대"
        pct = diff / base * 100
        sign = "+" if diff > 0 else ""
        return f"{new}대 ({sign}{diff}대, {sign}{pct:.0f}%)"

    stamp = fmt_time(weather["hour"], weather["minute"])
    print(f"\n{stamp} 지금 조건     {base}대")
    print(f"{stamp} 비가 오면     {gap(rain_count)}")
    print(f"{stamp} 기온 5℃↓     {gap(cold_count)}")
    if rain_count < base:
        print("비 소식만으로도 이용이 줄어드는 패턴입니다. 우천 예보가 있으면 따릉이 대신 다른 이동을 생각하는 편이 맞습니다.")
    else:
        print("이 조건에서는 비의 영향이 크지 않게 나왔습니다. 이미 밤이거나 겨울이면 비가 추가로 깎을 수요가 적을 수 있습니다.")


def main():
    bundle = load_bundle()
    print("서울 공공자전거 수요 예측")
    print(
        f"사용 모델: {bundle['selected']}  |  평가 R² {bundle['test_r2']:.3f}  |  "
        f"평균 오차 약 {bundle['test_mae']:.0f}대"
    )
    print("시간은 3:10 처럼 분 단위로 입력하세요. 모르는 값은 Enter(skip) 하면 됩니다.")
    while True:
        print("\n1) 이 시간 예상 대여 대수")
        print("2) 오늘 덜 붐비는 시간")
        print("3) 비·기온이 바뀌면 얼마나 달라지나")
        print("0) 종료")
        choice = input("선택: ").strip()
        if choice == "1":
            feature_one(bundle)
        elif choice == "2":
            feature_two(bundle)
        elif choice == "3":
            feature_three(bundle)
        elif choice == "0":
            print("종료합니다.")
            return
        else:
            print("0, 1, 2, 3 중에서 골라 주세요.")


if __name__ == "__main__":
    main()
