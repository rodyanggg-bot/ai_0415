import joblib
import numpy as np
import streamlit as st
from pathlib import Path


st.set_page_config(page_title="Iris Classifier App", page_icon="🌿", layout="centered")

# Custom styling for a cleaner visual identity.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Noto+Sans+TC:wght@400;600;700&display=swap');

    :root {
        --bg-top: #f3f9ff;
        --bg-mid: #fff8ef;
        --card: rgba(255, 255, 255, 0.86);
        --ink: #152238;
        --muted: #4d5f7a;
        --brand: #0f766e;
        --brand-2: #0ea5a0;
        --accent: #f59e0b;
    }

    .stApp {
        font-family: 'Noto Sans TC', 'Space Grotesk', sans-serif;
        background:
            radial-gradient(circle at 12% 12%, #d8f3ff 0%, transparent 34%),
            radial-gradient(circle at 88% 8%, #ffeac8 0%, transparent 36%),
            linear-gradient(135deg, var(--bg-top) 0%, var(--bg-mid) 46%, #fff 100%);
        color: var(--ink);
    }

    .main .block-container {
        max-width: 860px;
        padding-top: 2.1rem;
        padding-bottom: 2rem;
        animation: fadeIn 480ms ease-out;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .hero {
        background: var(--card);
        border: 1px solid rgba(15, 118, 110, 0.2);
        border-radius: 18px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 16px 38px rgba(20, 34, 56, 0.09);
        margin-bottom: 1rem;
    }

    .hero h1 {
        font-family: 'Space Grotesk', 'Noto Sans TC', sans-serif;
        margin: 0;
        font-size: 1.88rem;
        color: #0f172a;
        letter-spacing: 0.3px;
    }

    .hero p {
        margin: 0.35rem 0 0;
        color: var(--muted);
        font-size: 0.98rem;
        line-height: 1.55;
    }

    .result {
        border-radius: 14px;
        padding: 0.9rem 1rem;
        border: 1px solid rgba(14, 165, 160, 0.35);
        background: linear-gradient(140deg, rgba(15, 118, 110, 0.1), rgba(245, 158, 11, 0.08));
        margin-top: 1rem;
    }

    .result strong {
        color: #0b3d3b;
        font-size: 1.08rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATHS = {
    "KNN": BASE_DIR / "k-nearest_neighbors_model.joblib",
    "羅吉斯迴歸": BASE_DIR / "logistic_regression_model.joblib",
    "高斯貝葉斯": BASE_DIR / "gaussian_naive_bayes_model.joblib",
    "XGBoost": BASE_DIR / "xgboost_model.joblib",
}
IRIS_LABELS = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica",
}


@st.cache_resource
def load_model(model_name: str):
    path = MODEL_PATHS[model_name]
    if not path.exists():
        raise FileNotFoundError(f"找不到模型檔案: {path.name}")
    return joblib.load(path)


@st.cache_resource
def load_scaler():
    primary = BASE_DIR / "scaler_iris.joblib"
    fallback = BASE_DIR / "scaler.joblib"

    if primary.exists():
        return joblib.load(primary), primary.name
    if fallback.exists():
        return joblib.load(fallback), fallback.name

    raise FileNotFoundError("找不到 scaler_iris.joblib 或 scaler.joblib")


def main() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>Iris 分類模型預測</h1>
            <p>選擇模型並調整四個特徵值，系統會先做標準化再輸出預測品種。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("模型設定")
        model_name = st.selectbox(
            "請選擇分類模型",
            list(MODEL_PATHS.keys()),
            index=0,
        )

    scaler = None
    scaler_name = ""
    try:
        scaler, scaler_name = load_scaler()
        st.caption(f"已載入標準化器: {scaler_name}")
    except FileNotFoundError as err:
        st.error(str(err))

    st.subheader("輸入 Iris 特徵")
    col1, col2 = st.columns(2)

    with col1:
        sepal_length = st.slider("萼片長度 (cm)", min_value=4.0, max_value=8.0, value=5.8, step=0.1)
        petal_length = st.slider("花瓣長度 (cm)", min_value=1.0, max_value=7.0, value=4.3, step=0.1)

    with col2:
        sepal_width = st.slider("萼片寬度 (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1)
        petal_width = st.slider("花瓣寬度 (cm)", min_value=0.1, max_value=2.5, value=1.3, step=0.1)

    feature_vector = np.array([[sepal_length, sepal_width, petal_length, petal_width]], dtype=float)

    if st.button("開始預測", type="primary", use_container_width=True):
        if scaler is None:
            st.warning("缺少標準化器，無法進行預測。")
            return

        try:
            model = load_model(model_name)
            scaled_features = scaler.transform(feature_vector)
            pred = model.predict(scaled_features)[0]
            class_name = IRIS_LABELS.get(int(pred), f"未知類別({pred})")

            st.markdown(
                f"""
                <div class="result">
                    <strong>預測結果：</strong> {class_name}<br/>
                    <span>模型：{model_name}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(scaled_features)[0]
                st.write("各類別機率")
                st.bar_chart(
                    {
                        "Setosa": [float(probs[0])],
                        "Versicolor": [float(probs[1])],
                        "Virginica": [float(probs[2])],
                    }
                )

        except Exception as err:
            st.error(f"預測失敗: {err}")


if __name__ == "__main__":
    main()
