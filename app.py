import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Titanic, predykcja przeżycia",
    layout="centered",
)

MODEL_PATH = Path(__file__).parent / "titanic_model.pkl"


@st.cache_resource
def load_artifact():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


artifact = load_artifact()
model = artifact["model"]
feature_columns = artifact["feature_columns"]
fare_lower = artifact["fare_lower"]
fare_upper = artifact["fare_upper"]
age_medians = artifact["age_medians"]

st.title("Titanic, predykcja przeżycia pasażera")
st.write(
    "Aplikacja wykorzystuje model regresji logistycznej wytrenowany na zbiorze Titanic. "
    "Wprowadź dane pasażera w panelu bocznym, aby uzyskać predykcję."
)

st.sidebar.header("Dane pasażera")

pclass = st.sidebar.radio(
    "Klasa kajuty (Pclass)",
    options=[1, 2, 3],
    index=2,
    format_func=lambda x: {1: "1. klasa", 2: "2. klasa", 3: "3. klasa"}[x],
)

sex = st.sidebar.radio(
    "Płeć",
    options=["male", "female"],
    index=0,
    format_func=lambda x: "mężczyzna" if x == "male" else "kobieta",
)

default_age = age_medians.get(f"{sex}_{pclass}", 30.0)
age = st.sidebar.slider("Wiek (Age)", min_value=0, max_value=90, value=int(default_age), step=1)

sibsp = st.sidebar.slider(
    "Liczba rodzeństwa / małżonków na pokładzie (SibSp)",
    min_value=0, max_value=8, value=0, step=1,
)

parch = st.sidebar.slider(
    "Liczba rodziców / dzieci na pokładzie (Parch)",
    min_value=0, max_value=6, value=0, step=1,
)

fare = st.sidebar.slider(
    "Cena biletu (Fare)",
    min_value=0.0, max_value=300.0, value=32.0, step=0.5,
)

embarked = st.sidebar.selectbox(
    "Port zaokrętowania (Embarked)",
    options=["S", "C", "Q"],
    index=0,
    format_func=lambda x: {
        "S": "Southampton (S)",
        "C": "Cherbourg (C)",
        "Q": "Queenstown (Q)",
    }[x],
)

fare_clipped = float(np.clip(fare, fare_lower, fare_upper))

row = {
    "Pclass": pclass,
    "Age": age,
    "SibSp": sibsp,
    "Parch": parch,
    "Fare": fare_clipped,
    "Sex_male": 1 if sex == "male" else 0,
    "Embarked_Q": 1 if embarked == "Q" else 0,
    "Embarked_S": 1 if embarked == "S" else 0,
}
X = pd.DataFrame([[row[col] for col in feature_columns]], columns=feature_columns)

st.subheader("Wprowadzone dane")
display_df = pd.DataFrame({
    "Cecha": ["Klasa", "Płeć", "Wiek", "SibSp", "Parch", "Fare (po przycięciu)", "Embarked"],
    "Wartość": [pclass, sex, age, sibsp, parch, f"{fare_clipped:.2f}", embarked],
})
st.table(display_df)

if st.button("Wykonaj predykcję", use_container_width=True):
    proba = model.predict_proba(X)[0]
    pred = int(model.predict(X)[0])
    p_survive = float(proba[1])

    st.subheader("Wynik")
    if pred == 1:
        st.success("Pasażer przeżyłby katastrofę.")
    else:
        st.error("Pasażer nie przeżyłby katastrofy.")

    col1, col2 = st.columns(2)
    col1.metric("Prawdopodobieństwo przeżycia", f"{p_survive * 100:.1f}%")
    col2.metric("Prawdopodobieństwo śmierci", f"{(1 - p_survive) * 100:.1f}%")

    st.progress(p_survive, text=f"Szansa na przeżycie: {p_survive * 100:.1f}%")

st.caption(
    "Model: LogisticRegression (sklearn). Przygotowanie danych: uzupełnianie wieku medianą "
    "wg Sex+Pclass, przycinanie Fare metodą IQR, one-hot dla Sex i Embarked."
)
