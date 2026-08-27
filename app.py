import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide"
)

st.title("📰 Fake News Detection System")
st.write(
    "Enter a news headline or article text to classify it using a "
    "machine-learning text classifier."
)

st.warning(
    "Educational demo: this model predicts text patterns from its training "
    "data. It does not independently verify facts or prove that a news story is true."
)

st.divider()

DATA_FILE = "fake_news_dataset.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


@st.cache_resource
def train_model(data):
    X = data["text"].astype(str)
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                max_features=5000
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, X_test, y_test, predictions


try:
    data = load_data()
    model, accuracy, X_test, y_test, predictions = train_model(data)

except FileNotFoundError:
    st.error(
        f"Dataset '{DATA_FILE}' was not found. "
        "Keep it in the same folder as app.py."
    )
    st.stop()


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("🤖 Model Information")
st.sidebar.write("Algorithm: Logistic Regression")
st.sidebar.write("Feature extraction: TF-IDF")
st.sidebar.metric("Test Accuracy", f"{accuracy * 100:.2f}%")
st.sidebar.write(f"Training samples: {len(data)}")

st.sidebar.divider()
st.sidebar.info(
    "The included dataset is synthetic and intended for academic demonstration."
)


# -----------------------------
# Input
# -----------------------------
st.header("🔎 Check News")

news_text = st.text_area(
    "Paste the news headline or article text:",
    height=220,
    placeholder="Example: Government releases official report on renewable energy..."
)

st.caption("For better results, enter a complete headline or several sentences.")


if st.button(
    "🔍 Detect Fake News",
    type="primary",
    use_container_width=True
):

    if not news_text.strip():
        st.error("Please enter some news text first.")

    else:
        prediction = model.predict([news_text])[0]
        probabilities = model.predict_proba([news_text])[0]

        classes = model.classes_
        probability_map = dict(zip(classes, probabilities))

        predicted_probability = probability_map[prediction]

        st.divider()
        st.header("📊 Detection Result")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Prediction",
                prediction
            )

        with col2:
            st.metric(
                "Confidence",
                f"{predicted_probability * 100:.2f}%"
            )

        with col3:
            st.metric(
                "Word Count",
                len(news_text.split())
            )

        if prediction == "FAKE":
            st.error(
                "⚠️ The model classified this text as likely FAKE."
            )
        else:
            st.success(
                "✅ The model classified this text as likely REAL."
            )

        st.subheader("Confidence Scores")

        real_probability = probability_map.get("REAL", 0)
        fake_probability = probability_map.get("FAKE", 0)

        st.write(f"REAL: {real_probability * 100:.2f}%")
        st.progress(int(real_probability * 100))

        st.write(f"FAKE: {fake_probability * 100:.2f}%")
        st.progress(int(fake_probability * 100))

        st.subheader("📝 Text Analysis")

        analysis_col1, analysis_col2 = st.columns(2)

        with analysis_col1:
            st.write("**Characters:**", len(news_text))
            st.write("**Words:**", len(news_text.split()))

        with analysis_col2:
            sentences = [
                s for s in news_text.replace("!", ".").replace("?", ".").split(".")
                if s.strip()
            ]
            st.write("**Approx. sentences:**", len(sentences))
            st.write(
                "**Uppercase characters:**",
                sum(1 for char in news_text if char.isupper())
            )


# -----------------------------
# Dataset Preview
# -----------------------------
with st.expander("📂 View Training Dataset"):
    st.dataframe(
        data.head(20),
        use_container_width=True
    )


# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "Fake News Detection System | TF-IDF + Logistic Regression | "
    "Academic Machine Learning Project"
)
