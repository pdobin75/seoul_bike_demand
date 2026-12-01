# 서울 공공자전거 수요 예측

시간, 날씨, 계절 정보를 넣으면 서울 공공자전거의 시간당 대여 수를 예측하는 CLI 프로그램입니다.

## 실행 방법

```bash
pip install -r requirements.txt
python bike_model.py
python bike_app.py
```

## 기능

1. 이 시간 예상 대여 대수
2. 덜 붐비는 시간 찾기
3. 비·기온 변화에 따른 수요 차이

## 데이터

- UCI Machine Learning Repository: Seoul Bike Sharing Demand
- 파일: `data/SeoulBikeData.csv`

## 코드 구성

- `bike_model.py`: 모델 학습 및 `models/bike_model.joblib` 저장
- `bike_app.py`: 저장한 모델을 불러와 예측하는 응용 SW
