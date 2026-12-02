import pandas as pd
import streamlit as st

st.set_page_config(page_title="데이터 분석 대시보드", layout="wide")
st.title("분석 결과 웹 서비스")

uploaded_file = st.file_uploader("CSV 파일 업로드", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("데이터 미리보기")
    st.dataframe(df.head())

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        selected_col = st.selectbox("시각화할 열 선택", numeric_cols)
        st.line_chart(df[selected_col])
