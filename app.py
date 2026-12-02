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

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, recall_score, classification_report
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 시계열 데이터 분할 (시간에 기반한 성능 측정을 위해 shuffle=False)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 2. 특성 스케일링 (KNN, SVM 등 거리/경계 기반 모델을 위해 필수)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. 모델 정의
knn = KNeighborsClassifier(n_neighbors=5)
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
svm = SVC(probability=True, random_state=42) #확률 예측 및 Voting 연동을 위해 probability=True

# 보팅(Voting) 모델 정의 (소프트 보팅)
voting_clf = VotingClassifier(
    estimators=[('knn', knn), ('dt', dt), ('rf', rf), ('svm', svm)],
    voting='soft'
)

# 4. 모델 학습
# SVM과 KNN은 스케일된 데이터를 학습해야 성능이 보장되므로,
# 모든 모델의 데이터 포맷을 통일성 있게 X_train_scaled로 학습시키겠습니다.
models = {
    'KNN': knn,
    'DecisionTree': dt,
    'RandomForest': rf,
    'SVM': svm,
    'Voting': voting_clf
}

evaluation_results = []

print("=== 모델 학습 및 성능 평가 진행중 ===")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)

    # 평가지표 계산
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average='binary')
    recall = recall_score(y_test, pred, average='binary')

    evaluation_results.append({
        'Model': name,
        'Accuracy': acc,
        'F1-Score': f1,
        'Recall': recall
    })

# 결과를 데이터프레임으로 정리
results_df = pd.DataFrame(evaluation_results)
display(results_df)

# 5. 모델별 평가 지표 시각화
results_melted = results_df.melt(id_vars='Model', var_name='Metric', value_name='Score')

plt.figure(figsize=(12, 6))
sns.barplot(x='Model', y='Score', hue='Metric', data=results_melted, palette='viridis')
plt.title('Performance Comparison of ML Models (S&P500 Prediction)')
plt.xlabel('Models')
plt.ylabel('Score')
plt.ylim(0, 1.0)
plt.legend(loc='lower right')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
