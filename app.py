import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from datetime import datetime
import openai

# 페이지 설정
st.set_page_config(
    page_title="델리 기후 데이터 분석 챗봇",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 커스텀 CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(120deg, #2E86AB 0%, #A23B72 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 2rem;
        font-weight: 600;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        animation: fadeIn 0.5s;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    .assistant-message {
        background: #f0f2f6;
        color: #262730;
    }
</style>
""", unsafe_allow_html=True)

# OpenAI API 키 설정
@st.cache_resource
def setup_openai():
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
        openai.api_key = api_key
        return True
    except:
        return False

# 데이터 로드
@st.cache_data
def load_data():
    df = pd.read_csv('DailyDelhiClimateTest.csv')
    df['date'] = pd.to_datetime(df['date'])
    df = df.dropna()
    return df

# 회귀 분석 수행
@st.cache_data
def perform_regression(df):
    # 특성과 타겟 분리
    X = df[['humidity', 'wind_speed', 'meanpressure']]
    y = df['meantemp']
    
    # 학습/테스트 분할
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 모델 학습
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 예측
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # 평가 지표
    metrics = {
        'r2_train': r2_score(y_train, y_pred_train),
        'r2_test': r2_score(y_test, y_pred_test),
        'rmse_train': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'rmse_test': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'mae_train': mean_absolute_error(y_train, y_pred_train),
        'mae_test': mean_absolute_error(y_test, y_pred_test)
    }
    
    # 잔차 계산
    residuals_train = y_train - y_pred_train
    residuals_test = y_test - y_pred_test
    
    return model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test, metrics, residuals_train, residuals_test

# 데이터 요약 생성
def generate_data_summary(df, metrics):
    summary = f"""
## 📊 데이터 요약

**데이터 기간**: {df['date'].min().strftime('%Y-%m-%d')} ~ {df['date'].max().strftime('%Y-%m-%d')}
**총 데이터 포인트**: {len(df)}개

### 기후 변수 통계
- **평균 온도**: {df['meantemp'].mean():.2f}°C (범위: {df['meantemp'].min():.2f}°C ~ {df['meantemp'].max():.2f}°C)
- **평균 습도**: {df['humidity'].mean():.2f}% (범위: {df['humidity'].min():.2f}% ~ {df['humidity'].max():.2f}%)
- **평균 풍속**: {df['wind_speed'].mean():.2f} m/s (범위: {df['wind_speed'].min():.2f} ~ {df['wind_speed'].max():.2f} m/s)
- **평균 기압**: {df['meanpressure'].mean():.2f} hPa (범위: {df['meanpressure'].min():.2f} ~ {df['meanpressure'].max():.2f} hPa)

### 회귀 분석 결과
**모델**: 다중 선형 회귀 (습도, 풍속, 기압 → 온도 예측)

**성능 지표**:
- **R² Score (Train)**: {metrics['r2_train']:.4f}
- **R² Score (Test)**: {metrics['r2_test']:.4f}
- **RMSE (Train)**: {metrics['rmse_train']:.4f}°C
- **RMSE (Test)**: {metrics['rmse_test']:.4f}°C
- **MAE (Train)**: {metrics['mae_train']:.4f}°C
- **MAE (Test)**: {metrics['mae_test']:.4f}°C

**해석**: R² 값이 {metrics['r2_test']:.2f}로, 모델이 온도 변동의 약 {metrics['r2_test']*100:.1f}%를 설명합니다.
"""
    return summary

# 채팅 응답 생성 (스트리밍)
def generate_chat_response(messages, data_context):
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": f"""당신은 델리의 기후 데이터를 분석하는 전문 데이터 과학자입니다. 
사용자의 질문에 대해 다음 데이터와 회귀 분석 결과를 바탕으로 답변해주세요.

{data_context}

답변 시 다음을 고려하세요:
1. 통계적 근거를 제시하세요
2. 회귀 분석 결과를 활용하세요
3. 명확하고 이해하기 쉽게 설명하세요
4. 필요시 구체적인 수치를 인용하세요
5. 한국어로 답변하세요"""},
                *messages
            ],
            stream=True,
            temperature=0.7
        )
        
        for chunk in response:
            if chunk.choices[0].delta.get("content"):
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        yield f"오류가 발생했습니다: {str(e)}"

# 메인 앱
def main():
    st.markdown('<h1 class="main-header">🌡️ 델리 기후 데이터 분석 & AI 챗봇</h1>', unsafe_allow_html=True)
    
    # API 키 확인
    api_available = setup_openai()
    
    # 데이터 로드
    df = load_data()
    
    # 회귀 분석 수행
    model, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test, metrics, residuals_train, residuals_test = perform_regression(df)
    
    # 사이드바
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/temperature.png", width=80)
        st.markdown("### 📋 분석 정보")
        st.info(f"""
        **데이터 기간**  
        {df['date'].min().strftime('%Y-%m-%d')}  
        ~ {df['date'].max().strftime('%Y-%m-%d')}
        
        **총 데이터**: {len(df)}개  
        **변수**: 4개 (온도, 습도, 풍속, 기압)
        """)
        
        st.markdown("### 🎯 모델 성능")
        st.metric("R² Score", f"{metrics['r2_test']:.4f}", delta=f"{(metrics['r2_test']-metrics['r2_train']):.4f}")
        st.metric("RMSE", f"{metrics['rmse_test']:.2f}°C")
        st.metric("MAE", f"{metrics['mae_test']:.2f}°C")
        
        st.markdown("---")
        st.markdown("### 💡 사용 팁")
        st.markdown("""
        - **데이터 탭**: 원본 데이터 확인
        - **시각화 탭**: 인터랙티브 차트
        - **회귀 분석 탭**: 모델 성능 분석
        - **AI 챗봇 탭**: 결과 해석 질문
        """)
    
    # 탭 생성
    tab1, tab2, tab3, tab4 = st.tabs(["📊 데이터 개요", "📈 시각화", "🔬 회귀 분석", "💬 AI 챗봇"])
    
    # 탭 1: 데이터 개요
    with tab1:
        st.markdown("## 📊 데이터 개요")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("평균 온도", f"{df['meantemp'].mean():.1f}°C", 
                     delta=f"{df['meantemp'].std():.1f}°C 표준편차")
        with col2:
            st.metric("평균 습도", f"{df['humidity'].mean():.1f}%",
                     delta=f"{df['humidity'].std():.1f}% 표준편차")
        with col3:
            st.metric("평균 풍속", f"{df['wind_speed'].mean():.1f} m/s",
                     delta=f"{df['wind_speed'].std():.1f} m/s 표준편차")
        with col4:
            st.metric("평균 기압", f"{df['meanpressure'].mean():.1f} hPa",
                     delta=f"{df['meanpressure'].std():.1f} hPa 표준편차")
        
        st.markdown("### 📋 원본 데이터")
        st.dataframe(df, use_container_width=True, height=400)
        
        st.markdown("### 📊 기술 통계")
        st.dataframe(df.describe(), use_container_width=True)
    
    # 탭 2: 시각화
    with tab2:
        st.markdown("## 📈 데이터 시각화")
        
        # 시계열 차트
        st.markdown("### 🕐 시계열 트렌드")
        fig_time = make_subplots(
            rows=2, cols=2,
            subplot_titles=('평균 온도', '습도', '풍속', '평균 기압')
        )
        
        fig_time.add_trace(go.Scatter(x=df['date'], y=df['meantemp'], 
                                      mode='lines', name='온도', 
                                      line=dict(color='#FF6B6B', width=2)),
                          row=1, col=1)
        fig_time.add_trace(go.Scatter(x=df['date'], y=df['humidity'], 
                                      mode='lines', name='습도',
                                      line=dict(color='#4ECDC4', width=2)),
                          row=1, col=2)
        fig_time.add_trace(go.Scatter(x=df['date'], y=df['wind_speed'], 
                                      mode='lines', name='풍속',
                                      line=dict(color='#95E1D3', width=2)),
                          row=2, col=1)
        fig_time.add_trace(go.Scatter(x=df['date'], y=df['meanpressure'], 
                                      mode='lines', name='기압',
                                      line=dict(color='#F38181', width=2)),
                          row=2, col=2)
        
        fig_time.update_layout(height=600, showlegend=False, 
                              title_text="시간에 따른 기후 변수 변화")
        st.plotly_chart(fig_time, use_container_width=True)
        
        # 상관관계 히트맵
        st.markdown("### 🔥 상관관계 히트맵")
        corr_matrix = df[['meantemp', 'humidity', 'wind_speed', 'meanpressure']].corr()
        fig_corr = px.imshow(corr_matrix, 
                            text_auto='.3f',
                            color_continuous_scale='RdBu_r',
                            aspect='auto',
                            labels=dict(color="상관계수"))
        fig_corr.update_layout(height=500)
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # 분포 차트
        st.markdown("### 📊 변수 분포")
        col1, col2 = st.columns(2)
        
        with col1:
            fig_temp_dist = px.histogram(df, x='meantemp', nbins=30,
                                        title='온도 분포',
                                        color_discrete_sequence=['#FF6B6B'])
            fig_temp_dist.update_layout(showlegend=False)
            st.plotly_chart(fig_temp_dist, use_container_width=True)
            
        with col2:
            fig_humidity_dist = px.histogram(df, x='humidity', nbins=30,
                                            title='습도 분포',
                                            color_discrete_sequence=['#4ECDC4'])
            fig_humidity_dist.update_layout(showlegend=False)
            st.plotly_chart(fig_humidity_dist, use_container_width=True)
    
    # 탭 3: 회귀 분석
    with tab3:
        st.markdown("## 🔬 회귀 분석 결과")
        
        # 모델 계수
        st.markdown("### 📐 모델 계수")
        coef_df = pd.DataFrame({
            '변수': ['습도', '풍속', '평균 기압'],
            '계수': model.coef_,
            '절편': [model.intercept_, '', '']
        })
        st.dataframe(coef_df, use_container_width=True)
        
        st.markdown(f"""
        **회귀 방정식**:  
        온도 = {model.intercept_:.4f} + ({model.coef_[0]:.4f} × 습도) + ({model.coef_[1]:.4f} × 풍속) + ({model.coef_[2]:.4f} × 기압)
        """)
        
        # 실제값 vs 예측값
        st.markdown("### 🎯 실제값 vs 예측값")
        col1, col2 = st.columns(2)
        
        with col1:
            fig_train = go.Figure()
            fig_train.add_trace(go.Scatter(x=y_train, y=y_pred_train, 
                                          mode='markers',
                                          name='Train Data',
                                          marker=dict(color='#667eea', size=8, opacity=0.6)))
            fig_train.add_trace(go.Scatter(x=[y_train.min(), y_train.max()],
                                          y=[y_train.min(), y_train.max()],
                                          mode='lines',
                                          name='Perfect Prediction',
                                          line=dict(color='red', dash='dash')))
            fig_train.update_layout(title='학습 데이터',
                                   xaxis_title='실제 온도 (°C)',
                                   yaxis_title='예측 온도 (°C)',
                                   height=400)
            st.plotly_chart(fig_train, use_container_width=True)
        
        with col2:
            fig_test = go.Figure()
            fig_test.add_trace(go.Scatter(x=y_test, y=y_pred_test, 
                                         mode='markers',
                                         name='Test Data',
                                         marker=dict(color='#f093fb', size=8, opacity=0.6)))
            fig_test.add_trace(go.Scatter(x=[y_test.min(), y_test.max()],
                                         y=[y_test.min(), y_test.max()],
                                         mode='lines',
                                         name='Perfect Prediction',
                                         line=dict(color='red', dash='dash')))
            fig_test.update_layout(title='테스트 데이터',
                                  xaxis_title='실제 온도 (°C)',
                                  yaxis_title='예측 온도 (°C)',
                                  height=400)
            st.plotly_chart(fig_test, use_container_width=True)
        
        # 잔차 플롯
        st.markdown("### 📉 잔차 분석")
        col1, col2 = st.columns(2)
        
        with col1:
            fig_res_train = go.Figure()
            fig_res_train.add_trace(go.Scatter(x=y_pred_train, y=residuals_train,
                                              mode='markers',
                                              marker=dict(color='#667eea', size=8, opacity=0.6)))
            fig_res_train.add_hline(y=0, line_dash="dash", line_color="red")
            fig_res_train.update_layout(title='잔차 플롯 (학습)',
                                       xaxis_title='예측값',
                                       yaxis_title='잔차',
                                       height=400)
            st.plotly_chart(fig_res_train, use_container_width=True)
        
        with col2:
            fig_res_test = go.Figure()
            fig_res_test.add_trace(go.Scatter(x=y_pred_test, y=residuals_test,
                                             mode='markers',
                                             marker=dict(color='#f093fb', size=8, opacity=0.6)))
            fig_res_test.add_hline(y=0, line_dash="dash", line_color="red")
            fig_res_test.update_layout(title='잔차 플롯 (테스트)',
                                      xaxis_title='예측값',
                                      yaxis_title='잔차',
                                      height=400)
            st.plotly_chart(fig_res_test, use_container_width=True)
        
        # 성능 지표
        st.markdown("### 📊 성능 지표")
        metrics_df = pd.DataFrame({
            '지표': ['R² Score', 'RMSE', 'MAE'],
            '학습 데이터': [f"{metrics['r2_train']:.4f}", 
                         f"{metrics['rmse_train']:.4f}°C", 
                         f"{metrics['mae_train']:.4f}°C"],
            '테스트 데이터': [f"{metrics['r2_test']:.4f}", 
                          f"{metrics['rmse_test']:.4f}°C", 
                          f"{metrics['mae_test']:.4f}°C"]
        })
        st.dataframe(metrics_df, use_container_width=True)
    
    # 탭 4: AI 챗봇
    with tab4:
        st.markdown("## 💬 AI 챗봇 - 분석 결과 해석")
        
        if not api_available:
            st.error("⚠️ OpenAI API 키가 설정되지 않았습니다. Streamlit Secrets에 OPENAI_API_KEY를 추가해주세요.")
            st.info("""
            **로컬 테스트**: `.streamlit/secrets.toml` 파일에 다음을 추가하세요:
            ```toml
            OPENAI_API_KEY = "your-api-key-here"
            ```
            
            **Streamlit Cloud**: 앱 설정 > Secrets에서 추가하세요.
            """)
        else:
            # 채팅 히스토리 초기화
            if "messages" not in st.session_state:
                st.session_state.messages = []
            
            # 데이터 컨텍스트 생성
            data_context = generate_data_summary(df, metrics)
            
            # 채팅 히스토리 표시
            for message in st.session_state.messages:
                role_class = "user-message" if message["role"] == "user" else "assistant-message"
                role_emoji = "👤" if message["role"] == "user" else "🤖"
                st.markdown(f'<div class="chat-message {role_class}">{role_emoji} {message["content"]}</div>', 
                           unsafe_allow_html=True)
            
            # 사용자 입력
            user_input = st.chat_input("분석 결과에 대해 질문해보세요... (예: 온도와 습도의 관계는?)")
            
            if user_input:
                # 사용자 메시지 추가
                st.session_state.messages.append({"role": "user", "content": user_input})
                st.markdown(f'<div class="chat-message user-message">👤 {user_input}</div>', 
                           unsafe_allow_html=True)
                
                # AI 응답 생성 (스트리밍)
                with st.spinner("🤔 분석 중..."):
                    response_placeholder = st.empty()
                    full_response = ""
                    
                    for chunk in generate_chat_response(st.session_state.messages, data_context):
                        full_response += chunk
                        response_placeholder.markdown(f'<div class="chat-message assistant-message">🤖 {full_response}▌</div>', 
                                                     unsafe_allow_html=True)
                    
                    response_placeholder.markdown(f'<div class="chat-message assistant-message">🤖 {full_response}</div>', 
                                                 unsafe_allow_html=True)
                
                # 어시스턴트 메시지 추가
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            
            # 채팅 초기화 버튼
            if st.button("🔄 대화 초기화"):
                st.session_state.messages = []
                st.rerun()
            
            # 예시 질문
            st.markdown("### 💡 예시 질문")
            example_questions = [
                "온도와 습도 사이의 관계를 설명해주세요.",
                "회귀 모델의 성능이 좋은가요?",
                "어떤 변수가 온도에 가장 큰 영향을 미치나요?",
                "잔차 분석 결과는 어떤 의미인가요?",
                "모델을 개선할 수 있는 방법은 무엇인가요?"
            ]
            
            cols = st.columns(2)
            for i, question in enumerate(example_questions):
                with cols[i % 2]:
                    if st.button(question, key=f"example_{i}"):
                        st.session_state.messages.append({"role": "user", "content": question})
                        st.rerun()

if __name__ == "__main__":
    main()
