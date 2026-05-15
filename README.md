# Titanic — predykcja przeżycia (SUML)

Aplikacja Streamlit przewidująca, czy pasażer Titanica przeżyłby katastrofę. Wykorzystuje wytrenowany model regresji logistycznej (scikit-learn) zapisany w pliku pickle.

## Uruchomienie lokalne

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pliki

- `app.py` — aplikacja Streamlit
- `titanic_model.pkl` — zserializowany model + metadane (lista cech, granice IQR dla `Fare`, mediany wieku per `Sex`/`Pclass`)
- `train_model.py` — skrypt trenujący model (powtarza pipeline z notatnika Colab)
- `DSP_6.csv` — zbiór treningowy (Titanic)
- `requirements.txt` — zależności

## Cechy modelu

Pipeline preprocessingu:
- `Age` uzupełnione medianą per `Sex`+`Pclass`
- `Fare` przycięte metodą IQR
- one-hot dla `Sex` i `Embarked` (drop_first=True)
- `LogisticRegression(max_iter=500)`, `train_test_split(test_size=0.25, random_state=42)`

Dokładność na zbiorze testowym: ~0.82.
