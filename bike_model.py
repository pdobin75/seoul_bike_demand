"""서울 공공자전거 시간당 대여 수를 예측하는 회귀 모델을 만들고 저장한다.

실행:
    python bike_model.py

원본 파일은 UCI Seoul Bike Sharing Demand 이고, 온도 열에 도(°) 기호가
latin-1로 들어 있어서 utf-8로 열면 실패한다. 5장에서 본 인코딩 문제와 같다.
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "SeoulBikeData.csv"
FIG = ROOT / "figures"
MODEL_PATH = ROOT / "models" / "bike_model.joblib"
METRICS_PATH = ROOT / "results" / "metrics.json"

NUM_FEATURES = [
    "hour",
    "temp",
    "humidity",
    "wind",
    "visibility",
    "solar",
    "rainfall",
    "snowfall",
    "is_weekend",
]
CAT_FEATURES = ["season", "holiday"]
FEATURE_KO = {
    "hour": "시간",
    "temp": "기온",
    "humidity": "습도",
    "wind": "풍속",
    "visibility": "시정",
    "solar": "일사량",
    "rainfall": "강수량",
    "snowfall": "적설량",
    "is_weekend": "주말 여부",
    "season": "계절",
    "holiday": "공휴일",
}


def set_korean_font():
    plt.rcParams["axes.unicode_minus"] = False
    for name in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic"]:
        plt.rcParams["font.family"] = name
        return


def load_raw():
    # 열 이름의 °가 latin-1(바이트 0xB0)이다. 이름으로 찾지 않고 순서로 바꾼다.
    df = pd.read_csv(DATA, encoding="latin1")
    df.columns = [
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
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    return df


def wrangle(df):
    """운행 중지일과 이슬점 온도를 빼고, 주말 여부를 만든다."""
    closed = df["functioning"] != "Yes"
    # 운행하지 않은 날은 대여 수가 전부 0이다. 수요가 아니라 시스템 중단에 가깝다.
    work = df.loc[~closed].copy()
    work["is_weekend"] = (work["date"].dt.dayofweek >= 5).astype(int)
    # 이슬점은 기온과 거의 같이 움직인다. 둘 다 넣으면 선형 모델만 헷갈린다.
    work = work.drop(columns=["dewpoint", "functioning", "date"])
    return work, int(closed.sum())


def make_preprocess(scale):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUM_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CAT_FEATURES,
            ),
        ]
    )


def regression_scores(model, x_test, y_test):
    pred = model.predict(x_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = float(mean_squared_error(y_test, pred) ** 0.5)
    r2 = r2_score(y_test, pred)
    return {"mae": round(float(mae), 2), "rmse": round(rmse, 2), "r2": round(float(r2), 4), "pred": pred}


def grouped_importance(pipeline):
    pre = pipeline.named_steps["pre"]
    model = pipeline.named_steps["model"]
    names = list(pre.get_feature_names_out())
    values = model.feature_importances_
    grouped = {key: 0.0 for key in NUM_FEATURES + CAT_FEATURES}
    for name, value in zip(names, values):
        raw = name.split("__", 1)[-1]
        if raw.startswith("season"):
            key = "season"
        elif raw.startswith("holiday"):
            key = "holiday"
        else:
            key = raw
        grouped[key] = grouped.get(key, 0.0) + float(value)
    total = sum(grouped.values()) or 1.0
    return {k: round(v / total, 4) for k, v in grouped.items()}


def save_plots(work, y_test, pred, importance):
    FIG.mkdir(parents=True, exist_ok=True)
    set_korean_font()

    hourly = work.groupby("hour")["count"].mean()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(hourly.index, hourly.values, color="#3d6b4f")
    ax.set_xlabel("시간")
    ax.set_ylabel("평균 대여 수 (대)")
    ax.set_title("시간대별 평균 대여 수")
    ax.set_xticks(range(0, 24, 2))
    fig.tight_layout()
    fig.savefig(FIG / "hour_mean.png", dpi=140)
    plt.close(fig)

    order = ["Spring", "Summer", "Autumn", "Winter"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sns.boxplot(
        data=work,
        x="season",
        y="count",
        order=order,
        ax=ax,
        color="#d7e4d4",
        fliersize=2,
    )
    ax.set_xticks(range(4))
    ax.set_xticklabels(["봄", "여름", "가을", "겨울"])
    ax.set_xlabel("")
    ax.set_ylabel("시간당 대여 수")
    ax.set_title("계절별 대여 수")
    fig.tight_layout()
    fig.savefig(FIG / "season_box.png", dpi=140)
    plt.close(fig)

    corr_cols = ["count", "hour", "temp", "humidity", "wind", "visibility", "solar", "rainfall", "snowfall", "is_weekend"]
    corr = work[corr_cols].corr()
    labels = ["대여수", "시간", "기온", "습도", "풍속", "시정", "일사", "강수", "적설", "주말"]
    fig, ax = plt.subplots(figsize=(7.2, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGn", ax=ax, xticklabels=labels, yticklabels=labels)
    ax.set_title("변수 간 상관관계")
    fig.tight_layout()
    fig.savefig(FIG / "corr_heatmap.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(y_test, pred, s=10, alpha=0.35, color="#2f5d3a")
    lim = max(float(np.max(y_test)), float(np.max(pred)))
    ax.plot([0, lim], [0, lim], color="#888888", linewidth=1)
    ax.set_xlabel("실제 대여 수")
    ax.set_ylabel("예측 대여 수")
    ax.set_title("평가 데이터: 실제와 예측")
    fig.tight_layout()
    fig.savefig(FIG / "pred_vs_actual.png", dpi=140)
    plt.close(fig)

    items = sorted(importance.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh([FEATURE_KO.get(k, k) for k, _ in items], [v for _, v in items], color="#3d6b4f")
    ax.set_xlabel("중요도 (합이 1)")
    ax.set_title("랜덤 포레스트가 많이 본 변수")
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png", dpi=140)
    plt.close(fig)


def main():
    raw = load_raw()
    work, n_closed = wrangle(raw)
    x = work[NUM_FEATURES + CAT_FEATURES]
    y = work["count"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    candidates = {
        "선형 회귀": Pipeline(
            [("pre", make_preprocess(True)), ("model", LinearRegression())]
        ),
        "회귀 트리(깊이 8)": Pipeline(
            [
                ("pre", make_preprocess(False)),
                ("model", DecisionTreeRegressor(max_depth=8, random_state=42)),
            ]
        ),
        "그레이디언트 부스팅": Pipeline(
            [
                ("pre", make_preprocess(False)),
                ("model", GradientBoostingRegressor(random_state=42)),
            ]
        ),
        "랜덤 포레스트": Pipeline(
            [
                ("pre", make_preprocess(False)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=120,
                        max_depth=14,
                        min_samples_leaf=2,
                        max_features=0.7,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    rows = []
    fitted = {}
    for name, pipe in candidates.items():
        cv = cross_val_score(pipe, x_train, y_train, cv=3, scoring="r2", n_jobs=-1)
        pipe.fit(x_train, y_train)
        fitted[name] = pipe
        test = regression_scores(pipe, x_test, y_test)
        rows.append(
            {
                "model": name,
                "cv_r2": round(float(cv.mean()), 4),
                "train_r2": round(float(pipe.score(x_train, y_train)), 4),
                "test_r2": test["r2"],
                "test_mae": test["mae"],
                "test_rmse": test["rmse"],
            }
        )
        print(
            f"{name}: CV R2 {cv.mean():.3f} / 학습 {pipe.score(x_train, y_train):.3f} / 평가 {test['r2']:.3f}"
        )

    # 하이퍼파라미터는 학습 데이터 교차검증으로만 고른다.
    # GitHub 100MB 제한을 피하려고 트리 개수 상한을 낮춘다.
    rf_search = RandomizedSearchCV(
        candidates["랜덤 포레스트"],
        {
            "model__n_estimators": [80, 120],
            "model__max_depth": [12, 14],
            "model__min_samples_leaf": [2, 3],
            "model__max_features": [0.7, 0.9],
        },
        n_iter=5,
        cv=3,
        scoring="r2",
        random_state=42,
        n_jobs=-1,
    )
    rf_search.fit(x_train, y_train)
    tuned = rf_search.best_estimator_
    tuned_test = regression_scores(tuned, x_test, y_test)
    tuned_row = {
        "model": "랜덤 포레스트(튜닝)",
        "cv_r2": round(float(rf_search.best_score_), 4),
        "train_r2": round(float(tuned.score(x_train, y_train)), 4),
        "test_r2": tuned_test["r2"],
        "test_mae": tuned_test["mae"],
        "test_rmse": tuned_test["rmse"],
        "params": {k: v for k, v in rf_search.best_params_.items()},
    }
    print("튜닝 결과", tuned_row["params"], "CV", tuned_row["cv_r2"], "평가", tuned_row["test_r2"])

    # 제출 모델은 교차검증 점수가 가장 높은 쪽으로 고른다.
    best_name = "랜덤 포레스트(튜닝)"
    best_model = tuned
    best_test = tuned_test
    best_cv = tuned_row["cv_r2"]
    for row, name in zip(rows, fitted):
        if row["cv_r2"] > best_cv:
            best_name = name
            best_model = fitted[name]
            best_test = regression_scores(best_model, x_test, y_test)
            best_cv = row["cv_r2"]

    importance = {}
    if hasattr(best_model.named_steps["model"], "feature_importances_"):
        importance = grouped_importance(best_model)

    save_plots(work, y_test, best_test["pred"], importance or grouped_importance(tuned))

    # 앱에서 일사량·풍속·시정을 모를 때 쓸 중앙값. 정답(대여 수)은 쓰지 않는다.
    solar = (
        x_train.groupby(["season", "hour"])["solar"].median().round(3).to_dict()
    )
    solar_median = {f"{season}|{int(hour)}": float(val) for (season, hour), val in solar.items()}

    temp_dew_corr = float(
        pd.read_csv(DATA, encoding="latin1").iloc[:, [3, 7]].corr().iloc[0, 1]
    )

    summary = {
        "n_raw": int(len(raw)),
        "n_closed_removed": n_closed,
        "n_used": int(len(work)),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "date_min": str(raw["date"].min().date()),
        "date_max": str(raw["date"].max().date()),
        "count_mean": round(float(y.mean()), 1),
        "count_std": round(float(y.std()), 1),
        "temp_dew_corr_raw": round(temp_dew_corr, 3),
        "corr_with_count": {
            col: round(float(work[[col, "count"]].corr().iloc[0, 1]), 3)
            for col in ["hour", "temp", "humidity", "wind", "visibility", "solar", "rainfall", "snowfall", "is_weekend"]
        },
        "season_mean": {k: round(float(v), 1) for k, v in work.groupby("season")["count"].mean().items()},
        "holiday_mean": {k: round(float(v), 1) for k, v in work.groupby("holiday")["count"].mean().items()},
        "hour_mean": {str(k): round(float(v), 1) for k, v in work.groupby("hour")["count"].mean().items()},
        "models": rows,
        "tuned": tuned_row,
        "selected": best_name,
        "selected_test_r2": best_test["r2"],
        "selected_test_mae": best_test["mae"],
        "selected_test_rmse": best_test["rmse"],
        "importance": importance,
    }

    bundle = {
        "model": best_model,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "solar_median": solar_median,
        "wind_median": float(x_train["wind"].median()),
        "visibility_median": float(x_train["visibility"].median()),
        "selected": best_name,
        "test_r2": best_test["r2"],
        "test_mae": best_test["mae"],
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("저장", MODEL_PATH)
    print("평가 R2", best_test["r2"], "MAE", best_test["mae"], "RMSE", best_test["rmse"])


if __name__ == "__main__":
    main()
