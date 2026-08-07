import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).with_name("genre_knn.pkl")


def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        st.error(f"Model file not found at {MODEL_PATH}")
        return None
    except Exception as exc:
        st.error(f"Unable to load model: {exc}")
        return None


def format_probability_table(classes, probabilities):
    df = pd.DataFrame(
        {
            "Genre": classes,
            "Probability": probabilities,
        }
    )
    df["Probability"] = df["Probability"].map(lambda x: f"{x * 100:.1f}%")
    return df


def apply_styles():
    st.set_page_config(
        page_title="Music Genre Predictor",
        page_icon="\U0001F3B5",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
        .reportview-container, .main {
            background: radial-gradient(circle at top left, #0c1448 0%, #0a1d6f 50%, #051a49 100%);
            color: #e2efff;
            min-height: 100vh;
        }
        .block-container {
            max-width: 980px;
            padding: 2.5rem 1.5rem 2rem 1.5rem;
        }
        .stApp {
            margin: 0 auto;
        }
        .stButton>button {
            background: linear-gradient(135deg, #2563eb 0%, #38bdf8 100%);
            color: #ffffff;
            border: none;
            border-radius: 1rem;
            padding: 1rem 1.8rem;
            font-weight: 700;
            box-shadow: 0 16px 40px rgba(56, 189, 248, 0.22);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 22px 45px rgba(56, 189, 248, 0.32);
        }
        .stSlider>div>div>div>div {
            color: #e2efff;
        }
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
            color: #eff6ff;
        }
        .stTextInput>div>div>input, .stNumberInput>div>div>input {
            background: rgba(255,255,255,0.08);
            color: #dbeafe;
        }
        .card {
            background: rgba(7, 30, 78, 0.96);
            border: 1px solid rgba(59, 130, 246, 0.24);
            border-radius: 1.5rem;
            padding: 1.8rem;
            box-shadow: 0 28px 90px rgba(8, 31, 79, 0.35);
            margin-bottom: 2rem;
        }
        .stTable td, .stTable th {
            color: #dbeafe;
        }
        .css-1d391kg, .css-1y4p8pa {
            color: #eff6ff;
        }
        .stMarkdown div p {
            line-height: 1.7;
        }
        .stDivider {
            margin: 1.8rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    apply_styles()

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h1>Static Music Genre Predictor</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#cbd5e1; font-size:1rem;'>This static-style page uses a pre-trained KNN model to predict the music genre from feature sliders.</p>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    model = load_model()
    if model is None:
        return

    with st.form("genre_prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            tempo = st.slider("Tempo (BPM)", min_value=60, max_value=200, value=120, step=1)
            energy = st.slider("Energy", min_value=0.0, max_value=1.0, value=0.7, step=0.01)
        with col2:
            danceability = st.slider("Danceability", min_value=0.0, max_value=1.0, value=0.65, step=0.01)
            acousticness = st.slider("Acousticness", min_value=0.0, max_value=1.0, value=0.15, step=0.01)

        submitted = st.form_submit_button("Predict Genre")

    if submitted:
        features = np.array([[tempo, energy, danceability, acousticness]], dtype=float)

        try:
            prediction = model.predict(features)
            predicted_genre = prediction[0]
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"<h2>Predicted Genre</h2>")
        st.markdown(
            f"<p style='font-size:2rem; font-weight:700; color:#22c55e;'>{predicted_genre}</p>",
            unsafe_allow_html=True,
        )

        if hasattr(model, "predict_proba"):
            try:
                probabilities = model.predict_proba(features)[0]
                classes = model.classes_
                prob_table = pd.DataFrame(
                    {
                        "Genre": classes,
                        "Probability": probabilities,
                    }
                )
                prob_table = prob_table.sort_values("Probability", ascending=False).reset_index(drop=True)

                st.markdown("<hr style='border-color:#334155;'>", unsafe_allow_html=True)
                st.markdown("<h3>Prediction Probabilities</h3>", unsafe_allow_html=True)
                st.table(
                    prob_table.assign(Probability=lambda df: (df["Probability"] * 100).map("{:.1f}%".format))
                )
                st.bar_chart(
                    pd.DataFrame(
                        {"Probability": prob_table["Probability"].astype(float)},
                        index=prob_table["Genre"],
                    )
                )
            except Exception as exc:
                st.warning(f"Probability display unavailable: {exc}")
        else:
            st.warning("Model does not support probability estimates.")

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        "<div style='color:#94a3b8; font-size:0.9rem; margin-top:1rem;'>Model loaded from <strong>genre_knn.pkl</strong>. Adjust the sliders and hit Predict Genre to see results.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
