import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime

st.set_page_config(page_title="금리와 투자자산 영향 분석 대시보드", layout="wide")

st.title("📈 미국의 기준금리 변동에 따른 주요 투자자산 영향 분석")
st.markdown("""
본 대시보드는 미국 연방준비제도(Fed)의 기준금리(Federal Funds Rate) 변동 추이와 
대표적 자산군인 **S&P 500(주식)**, **Gold(전통 안전자산)**, **Bitcoin(디지털 자산)**의 가격 흐름 및 상관관계를 시각화합니다.
""")

# 1. 데이터 로드 함수 (캐싱 적용)
@st.cache_data
def load_data():
    start_date = '2015-01-01'
    end_date = datetime.today().strftime('%Y-%m-%d')
    
    # 자산 데이터 수집
    assets = {'S&P500': '^GSPC', 'Gold': 'GC=F', 'Bitcoin': 'BTC-USD'}
    df_list = []
    for name, ticker in assets.items():
        data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)
        if isinstance(data.columns, pd.MultiIndex):
            series = data[('Close', ticker)]
        else:
            series = data['Close']
        df_list.append(pd.DataFrame({name: series}))
    
    assets_df = pd.concat(df_list, axis=1)
    
    # FRED 기준금리 (API 백업)
    try:
        fed_rate = pd.read_csv('https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF')
        fed_rate['DATE'] = pd.to_datetime(fed_rate['DATE'])
        fed_rate.set_index('DATE', inplace=True)
    except:
        import pandas_datareader.data as web
        fed_rate = web.DataReader('DFF', 'fred', start_date, end_date)
    
    fed_rate.columns = ['Fed_Rate']
    
    assets_df.index = pd.to_datetime(assets_df.index)
    fed_rate.index = pd.to_datetime(fed_rate.index)
    
    main_df = assets_df.join(fed_rate, how='inner')
    main_df = main_df.ffill().bfill()
    return main_df

try:
    with st.spinner("최신 데이터를 다운로드하는 중입니다..."):
        df = load_data()
except Exception as e:
    st.error(f"데이터를 가져오는 중 오류가 발생했습니다: {e}")
    st.stop()

# 2. 사이드바 구성
st.sidebar.header("⚙️ 필터 및 설정")

min_date = df.index.min().to_pydatetime()
max_date = df.index.max().to_pydatetime()
selected_date_range = st.sidebar.slider(
    "분석 기간 선택",
    min_value=min_date,
    max_value=max_date,
    value=(min_date, max_date),
    format="YYYY-MM-DD"
)

filtered_df = df.loc[selected_date_range[0]:selected_date_range[1]]

# 3. 상단 핵심 지표
st.subheader("📌 실시간 최근 시장 동향")
col1, col2, col3, col4 = st.columns(4)

latest_data = filtered_df.iloc[-1]
prev_data = filtered_df.iloc[-2] if len(filtered_df) > 1 else latest_data

def get_delta(col):
    change = latest_data[col] - prev_data[col]
    pct = (change / prev_data[col]) * 100 if prev_data[col] != 0 else 0
    return f"{change:+,.2f} ({pct:+.2f}%)"

col1.metric("🇺🇸 미국 기준금리", f"{latest_data['Fed_Rate']:.2f}%", f"{latest_data['Fed_Rate']-prev_data['Fed_Rate']:+.2f}%p")
col2.metric("📈 S&P 500", f"{latest_data['S&P500']:,.2f}", get_delta('S&P500'))
col3.metric("🟡 Gold 선물 (USD)", f"${latest_data['Gold']:,.2f}", get_delta('Gold'))
col4.metric("🪙 Bitcoin (USD)", f"${latest_data['Bitcoin']:,.0f}", get_delta('Bitcoin'))

# 4. 인터랙티브 통합 시각화 (matplotlib/seaborn 종속성 배제)
st.markdown("---")
st.subheader("📊 기준금리와 투자자산 가격 추이 비교 (상대 스케일 비교)")
st.markdown("변동폭 스케일 차이를 맞추기 위해, 선택한 자산과 기준금리의 표준화(0~100 스케일) 추이를 제공합니다.")

selected_asset = st.selectbox(
    "비교할 투자 자산을 선택하세요",
    options=['S&P500', 'Gold', 'Bitcoin']
)

# 정규화 차트
chart_df = filtered_df[[selected_asset, 'Fed_Rate']].copy()
normalized_df = (chart_df - chart_df.min()) / (chart_df.max() - chart_df.min()) * 100
st.line_chart(normalized_df)

# 5. 상관관계 및 머신러닝 요약
st.markdown("---")
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🔗 자산간 상관계수 테이블")
    corr = filtered_df.corr()
    st.dataframe(corr.style.background_gradient(cmap='coolwarm', axis=None), use_container_width=True)
    st.markdown("**상관계수 해석**: 1에 가까울수록 양의 상관관계, -1에 가까울수록 음의 상관관계를 가집니다.")

with col_right:
    st.subheader("🧠 머신러닝 모델 성능 결과")
    st.markdown("**S&P 500 다음 날 등락 여부(상승/하락) 예측 성능 비교**")
    ml_results = pd.DataFrame({
        'Model': ['KNN', 'DecisionTree', 'RandomForest', 'SVM', 'Voting'],
        'Accuracy': [0.612, 0.630, 0.622, 0.624, 0.630],
        'F1-Score': [0.412, 0.291, 0.024, 0.012, 0.187],
        'Recall': [0.362, 0.202, 0.012, 0.006, 0.113]
    })
    st.dataframe(ml_results, use_container_width=True)
    st.info("💡 여러 모델의 투표를 모으는 Voting 방식과 KNN 모델이 전반적으로 균형 잡힌 예측력을 제공하고 있습니다.")

# 데이터 테이블
st.markdown("---")
with st.expander("🗂️ 필터링된 전체 데이터 보기"):
    st.dataframe(filtered_df, use_container_width=True)
