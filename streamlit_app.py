from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor" / "preprocessor.pkl"
SELECTOR_PATH = PROJECT_ROOT / "models" / "feature_selector" / "selector.pkl"
LABEL_ENCODER_PATH = PROJECT_ROOT / "models" / "preprocessor" / "label_encoder.pkl"
SELECTED_COLUMNS_PATH = PROJECT_ROOT / "models" / "feature_selector" / "selected_columns.pkl"
FINAL_MODEL_PATH = PROJECT_ROOT / "models" / "final" / "final_model.pkl"

INPUT_COLUMNS = [
    "Marketing expense",
    "Production expense",
    "Multiplex coverage",
    "Budget",
    "Movie_length",
    "Lead_ Actor_Rating",
    "Lead_Actress_rating",
    "Director_rating",
    "Producer_rating",
    "Critic_rating",
    "Trailer_views",
    "3D_available",
    "Time_taken",
    "Twitter_hastags",
    "Genre",
    "Avg_age_actors",
    "Num_multiplex",
    "Collection",
]

TRANSFORMED_COLUMNS = [
    "Marketing expense",
    "Production expense",
    "Multiplex coverage",
    "Budget",
    "Movie_length",
    "Lead_ Actor_Rating",
    "Lead_Actress_rating",
    "Director_rating",
    "Producer_rating",
    "Critic_rating",
    "Trailer_views",
    "Time_taken",
    "Twitter_hastags",
    "Avg_age_actors",
    "Num_multiplex",
    "Collection",
    "3D_available_NO",
    "3D_available_YES",
    "Genre_Action",
    "Genre_Comedy",
    "Genre_Drama",
    "Genre_Thriller",
]

SAMPLE_RECORD = {
    "Marketing expense": 35.5,
    "Production expense": 65.2,
    "Multiplex coverage": 0.45,
    "Budget": 38000.0,
    "Movie_length": 142.0,
    "Lead_ Actor_Rating": 8.2,
    "Lead_Actress_rating": 8.0,
    "Director_rating": 8.1,
    "Producer_rating": 7.9,
    "Critic_rating": 8.3,
    "Trailer_views": 550000.0,
    "3D_available": "YES",
    "Time_taken": 110.0,
    "Twitter_hastags": 240.0,
    "Genre": "Thriller",
    "Avg_age_actors": 30.0,
    "Num_multiplex": 520.0,
    "Collection": 52000.0,
}


@st.cache_resource
def load_artifacts():
    return {
        "preprocessor": joblib.load(PREPROCESSOR_PATH),
        "selector": joblib.load(SELECTOR_PATH),
        "label_encoder": joblib.load(LABEL_ENCODER_PATH),
        "selected_columns": joblib.load(SELECTED_COLUMNS_PATH),
        "model": joblib.load(FINAL_MODEL_PATH),
    }


def predict_record(record, artifacts):
    input_df = pd.DataFrame([record])[INPUT_COLUMNS]
    transformed_array = artifacts["preprocessor"].transform(input_df)
    transformed_df = pd.DataFrame(transformed_array, columns=TRANSFORMED_COLUMNS, index=input_df.index)
    selected_array = artifacts["selector"].transform(transformed_df)
    selected_df = pd.DataFrame(selected_array, columns=artifacts["selected_columns"], index=input_df.index)

    predicted_encoded = artifacts["model"].predict(selected_df)
    predicted_label = artifacts["label_encoder"].inverse_transform(np.asarray(predicted_encoded, dtype=int))[0]

    result = {"predicted_class": str(predicted_label)}

    if hasattr(artifacts["model"], "predict_proba"):
        probabilities = artifacts["model"].predict_proba(selected_df)[0]
        class_probabilities = {
            str(class_name): float(probability)
            for class_name, probability in zip(artifacts["label_encoder"].classes_, probabilities)
        }
        result["confidence"] = float(np.max(probabilities))
        result["class_probabilities"] = class_probabilities

    return result


def set_sample_values():
    for key, value in SAMPLE_RECORD.items():
        st.session_state[key] = value


st.set_page_config(
    page_title="Ensemble Movie Classification",
    page_icon="clapper",
    layout="wide",
)

st.title("Ensemble Movie Classification")
st.caption("Streamlit interface for the trained Oscar win prediction pipeline.")

try:
    artifacts = load_artifacts()
except Exception as error:
    st.error(f"Could not load saved model artifacts: {error}")
    st.stop()

top_left, top_right = st.columns([3, 1])
with top_left:
    st.write("Enter movie features below and click predict to score a new record.")
with top_right:
    if st.button("Load Sample Values", use_container_width=True):
        set_sample_values()
        st.rerun()

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        marketing_expense = st.number_input("Marketing expense", value=st.session_state.get("Marketing expense", 35.5), key="Marketing expense")
        production_expense = st.number_input("Production expense", value=st.session_state.get("Production expense", 65.2), key="Production expense")
        multiplex_coverage = st.number_input("Multiplex coverage", value=st.session_state.get("Multiplex coverage", 0.45), key="Multiplex coverage")
        budget = st.number_input("Budget", value=st.session_state.get("Budget", 38000.0), key="Budget")
        movie_length = st.number_input("Movie length", value=st.session_state.get("Movie_length", 142.0), key="Movie_length")
        lead_actor_rating = st.number_input("Lead actor rating", value=st.session_state.get("Lead_ Actor_Rating", 8.2), key="Lead_ Actor_Rating")
        lead_actress_rating = st.number_input("Lead actress rating", value=st.session_state.get("Lead_Actress_rating", 8.0), key="Lead_Actress_rating")
        director_rating = st.number_input("Director rating", value=st.session_state.get("Director_rating", 8.1), key="Director_rating")
        producer_rating = st.number_input("Producer rating", value=st.session_state.get("Producer_rating", 7.9), key="Producer_rating")

    with col2:
        critic_rating = st.number_input("Critic rating", value=st.session_state.get("Critic_rating", 8.3), key="Critic_rating")
        trailer_views = st.number_input("Trailer views", value=st.session_state.get("Trailer_views", 550000.0), key="Trailer_views")
        three_d_available = st.selectbox("3D available", ["NO", "YES"], index=["NO", "YES"].index(st.session_state.get("3D_available", "YES")), key="3D_available")
        time_taken = st.number_input("Time taken", value=st.session_state.get("Time_taken", 110.0), key="Time_taken")
        twitter_hastags = st.number_input("Twitter hastags", value=st.session_state.get("Twitter_hastags", 240.0), key="Twitter_hastags")
        genre = st.selectbox("Genre", ["Action", "Comedy", "Drama", "Thriller"], index=["Action", "Comedy", "Drama", "Thriller"].index(st.session_state.get("Genre", "Thriller")), key="Genre")
        avg_age_actors = st.number_input("Average age of actors", value=st.session_state.get("Avg_age_actors", 30.0), key="Avg_age_actors")
        num_multiplex = st.number_input("Number of multiplex", value=st.session_state.get("Num_multiplex", 520.0), key="Num_multiplex")
        collection = st.number_input("Collection", value=st.session_state.get("Collection", 52000.0), key="Collection")

    submitted = st.form_submit_button("Predict Oscar Outcome", use_container_width=True)

if submitted:
    record = {
        "Marketing expense": marketing_expense,
        "Production expense": production_expense,
        "Multiplex coverage": multiplex_coverage,
        "Budget": budget,
        "Movie_length": movie_length,
        "Lead_ Actor_Rating": lead_actor_rating,
        "Lead_Actress_rating": lead_actress_rating,
        "Director_rating": director_rating,
        "Producer_rating": producer_rating,
        "Critic_rating": critic_rating,
        "Trailer_views": trailer_views,
        "3D_available": three_d_available,
        "Time_taken": time_taken,
        "Twitter_hastags": twitter_hastags,
        "Genre": genre,
        "Avg_age_actors": avg_age_actors,
        "Num_multiplex": num_multiplex,
        "Collection": collection,
    }

    try:
        prediction = predict_record(record, artifacts)
    except Exception as error:
        st.error(f"Prediction failed: {error}")
    else:
        st.success("Prediction completed successfully.")
        st.subheader(f"Predicted Class: {prediction['predicted_class']}")

        confidence = prediction.get("confidence")
        if confidence is not None:
            st.metric("Confidence", f"{confidence * 100:.2f}%")
            st.progress(float(confidence))

        class_probabilities = prediction.get("class_probabilities")
        if class_probabilities:
            probability_df = pd.DataFrame(
                {
                    "Class": list(class_probabilities.keys()),
                    "Probability": [round(value * 100, 2) for value in class_probabilities.values()],
                }
            )
            st.subheader("Class Probabilities")
            st.dataframe(probability_df, use_container_width=True, hide_index=True)

        st.subheader("Submitted Record")
        st.dataframe(pd.DataFrame([record]), use_container_width=True, hide_index=True)
