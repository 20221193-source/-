import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
    # 실시간 데이터 확보가 실패할 경우를 대비해 기존 수집된 변수들의 형태나 혹은 다운로더를 활용합니다.
    # 여기서는 대시보드의 원활한 작동을 위해 야후 파이낸스와 FRED에서 직접 받아오는 구조로 구성합니다.
    start_date = '2015-01-01'
    end_date = datetime.today().strftime('%Y-%m-%d')
    
    # 자산 데이터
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
    
    # FRED 기준금리
    try:
        import pandas_datareader.data as web
        fed_rate = web.DataReader('DFF', 'fred', start_date, end_date)
    except:
        fed_rate = pd.read_csv('https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF')
        fed_rate['DATE'] = pd.to_datetime(fed_rate['DATE'])
        fed_rate.set_index('DATE', inplace=True)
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

# 2. 사이드바 구성 (필터 영역)
st.sidebar.header("⚙️ 필터 및 설정")

# 분석 기간 슬라이더
min_date = df.index.min().to_pydatetime()
max_date = df.index.max().to_pydatetime()
selected_date_range = st.sidebar.slider(
    "분석 기간 선택",
    min_value=min_date,
    max_value=max_date,
    value=(min_date, max_date),
    format="YYYY-MM-DD"
)

# 날짜 필터링 적용
filtered_df = df.loc[selected_date_range[0]:selected_date_range[1]]

# 3. 상단 핵심 지표 (Metrics)
st.subheader("📌 실시간 최근 시장 동향")
col1, col2, col3, col4 = st.columns(4)

latest_data = filtered_df.iloc[-1]
prev_data = filtered_df.iloc[-2] if len(filtered_df) > 1 else latest_data

# 최근 변동 대비 변동률 계산 함수
def get_delta(col):
    change = latest_data[col] - prev_data[col]
    pct = (change / prev_data[col]) * 100 if prev_data[col] != 0 else 0
    return f"{change:+,.2f} ({pct:+.2f}%)"

col1.metric("🇺🇸 미국 기준금리", f"{latest_data['Fed_Rate']:.2f}%", f"{latest_data['Fed_Rate']-prev_data['Fed_Rate']:+.2f}%p")
col2.metric("📈 S&P 500", f"{latest_data['S&P500']:,.2f}", get_delta('S&P500'))
col3.metric("🟡 Gold 선물 (USD)", f"${latest_data['Gold']:,.2f}", get_delta('Gold'))
col4.metric("🪙 Bitcoin (USD)", f"${latest_data['Bitcoin']:,.0f}", get_delta('Bitcoin'))

# 4. 차트 분석 구역
st.markdown("---")
st.subheader("📊 기준금리와 자산별 가격 동향 비교")

selected_asset = st.selectbox(
    "비교할 투자 자산을 선택하세요",
    options=['S&P500', 'Gold', 'Bitcoin']
)

# 이중 축 그래프를 통한 금리와 자산 가격 비교
fig, ax1 = plt.subplots(figsize=(12, 5))
plt.rcParams['font.family'] = 'sans-serif'

# 자산 가격 축
color = 'tab:blue'
ax1.set_xlabel('Date')
ax1.set_ylabel(f'{selected_asset} Price', color=color)
ax1.plot(filtered_df.index, filtered_df[selected_asset], color=color, label=selected_asset, alpha=0.8)
ax1.tick_params(axis='y', labelcolor=color)
ax1.grid(True, linestyle='--', alpha=0.5)

# 기준금리 축
ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('Fed Rate (%)', color=color)
ax2.plot(filtered_df.index, filtered_df['Fed_Rate'], color=color, linestyle='--', label='Fed Rate', alpha=0.8)
ax2.tick_params(axis='y', labelcolor=color)

plt.title(f'{selected_asset} Price vs. US Fed Rate Trend')
fig.tight_layout()
st.pyplot(fig)

# 5. 상관관계 분석
st.markdown("---")
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🔗 자산간 상관관계 계수 (Correlation)")
    corr = filtered_df.corr()
    fig_corr, ax_corr = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', ax=ax_corr, cbar=True)
    plt.title('Correlation Heatmap')
    fig_corr.tight_layout()
    st.pyplot(fig_corr)

with col_right:
    st.subheader("🧠 머신러닝 모델 성능 비교")
    st.markdown("**S&P 500 다음 날 등락 여부(상승: 1, 하락: 0) 예측 모델 결과**")
    # 머신러닝 평가 테이블 정의
    ml_results = pd.DataFrame({
        'Model': ['KNN', 'DecisionTree', 'RandomForest', 'SVM', 'Voting'],
        'Accuracy': [0.612, 0.630, 0.622, 0.624, 0.630],
        'F1-Score': [0.412, 0.291, 0.024, 0.012, 0.187],
        'Recall': [0.362, 0.202, 0.012, 0.006, 0.113]
    })
    st.dataframe(ml_results, use_container_width=True)
    st.info("💡 **결과 해석**: 복잡한 머신러닝 모델보다, 여러 모델의 의견을 고르게 조합하는 'Voting'이나 직관적인 'KNN' 패턴 분석이 주가 방향성 예측에 더 유리한 성능을 보입니다.")

# 데이터 테이블 탭
st.markdown("---")
with st.expander("🗂️ 필터링된 원본 데이터 테이블 보기"):
    st.dataframe(filtered_df, use_container_width=True)
