# 🌡️ 델리 기후 데이터 분석 & AI 챗봇

인도 델리의 일일 기후 데이터에 대한 회귀 분석 결과를 해석하는 Streamlit 기반 채팅형 인터페이스입니다.

## ✨ 주요 기능

### 📊 데이터 분석
- 델리의 일일 기후 데이터 (온도, 습도, 풍속, 기압)
- 다중 선형 회귀 분석으로 온도 예측
- 통계적 지표 계산 (R², RMSE, MAE)

### 📈 인터랙티브 시각화
- 시계열 트렌드 차트
- 상관관계 히트맵
- 회귀 분석 결과 시각화 (실제값 vs 예측값)
- 잔차 분석 플롯
- 변수 분포 히스토그램

### 💬 AI 챗봇
- OpenAI GPT-4 기반 스트리밍 응답
- 회귀 분석 결과에 대한 자연어 질의응답
- 데이터 기반 인사이트 제공
- 채팅 히스토리 관리

## 🚀 로컬 실행 방법

### 1. 의존성 설치
```bash
pip install -r requirements.txt
```

### 2. API 키 설정
`.streamlit/secrets.toml` 파일이 이미 생성되어 있습니다. 다른 API 키를 사용하려면 해당 파일을 수정하세요.

### 3. 애플리케이션 실행
```bash
streamlit run app.py
```

브라우저가 자동으로 열리며 `http://localhost:8501`에서 앱을 확인할 수 있습니다.

## ☁️ Streamlit Cloud 배포 방법

### 1. GitHub 저장소 생성
이 프로젝트를 GitHub 저장소에 업로드합니다.

**중요**: `.streamlit/secrets.toml` 파일은 `.gitignore`에 추가하여 GitHub에 업로드하지 마세요!

`.gitignore` 파일 생성:
```
.streamlit/secrets.toml
__pycache__/
*.pyc
.DS_Store
```

### 2. Streamlit Cloud 배포
1. [share.streamlit.io](https://share.streamlit.io)에 접속
2. GitHub 계정으로 로그인
3. "New app" 클릭
4. 저장소, 브랜치, 파일 경로(`app.py`) 선택
5. "Advanced settings" > "Secrets" 클릭
6. 다음 내용 추가:
```toml
OPENAI_API_KEY = "your-api-key-here"
```
7. "Deploy!" 클릭

### 3. 데이터 파일 확인
`DailyDelhiClimateTest.csv` 파일이 `app.py`와 같은 디렉토리에 있는지 확인하세요.

## 📁 프로젝트 구조

```
climate-chat-app/
├── app.py                          # 메인 Streamlit 애플리케이션
├── DailyDelhiClimateTest.csv       # 델리 기후 데이터
├── requirements.txt                # Python 의존성
├── .streamlit/
│   ├── config.toml                 # Streamlit 설정
│   └── secrets.toml                # API 키 (로컬용, Git에 업로드 금지!)
└── README.md                       # 프로젝트 문서
```

## 📊 데이터 정보

- **출처**: 델리 일일 기후 데이터
- **기간**: 2017년 1월 ~ 4월
- **변수**:
  - `date`: 날짜
  - `meantemp`: 평균 온도 (°C)
  - `humidity`: 습도 (%)
  - `wind_speed`: 풍속 (m/s)
  - `meanpressure`: 평균 기압 (hPa)

## 🔬 회귀 분석 모델

**모델 유형**: 다중 선형 회귀  
**독립 변수**: 습도, 풍속, 평균 기압  
**종속 변수**: 평균 온도

**방정식**:
```
온도 = β₀ + β₁(습도) + β₂(풍속) + β₃(기압) + ε
```

## 💡 사용 예시

### 채팅 질문 예시
- "온도와 습도 사이의 관계를 설명해주세요."
- "회귀 모델의 성능이 좋은가요?"
- "어떤 변수가 온도에 가장 큰 영향을 미치나요?"
- "잔차 분석 결과는 어떤 의미인가요?"
- "모델을 개선할 수 있는 방법은 무엇인가요?"

## 🛠️ 기술 스택

- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: scikit-learn
- **Visualization**: Plotly
- **AI**: OpenAI GPT-4

## 📝 라이선스

이 프로젝트는 교육 목적으로 제작되었습니다.

## 🤝 기여

버그 리포트나 기능 제안은 이슈로 등록해주세요!

---

Made with ❤️ using Streamlit
