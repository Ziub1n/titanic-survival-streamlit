import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("DSP_6.csv")

df["Age"] = df.groupby(["Sex", "Pclass"])["Age"].transform(
    lambda x: x.fillna(x.median())
)
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)
IQR = Q3 - Q1
fare_lower = Q1 - 1.5 * IQR
fare_upper = Q3 + 1.5 * IQR
df["Fare"] = df["Fare"].clip(fare_lower, fare_upper)

df = df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)
df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True)

feature_columns = [c for c in df.columns if c != "Survived"]
X = df[feature_columns]
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"Accuracy: {acc:.4f}")

artifact = {
    "model": model,
    "feature_columns": feature_columns,
    "fare_lower": float(fare_lower),
    "fare_upper": float(fare_upper),
    "age_medians": (
        df.assign(Age=pd.read_csv("DSP_6.csv")["Age"])
        if False
        else None
    ),
}

age_medians = (
    pd.read_csv("DSP_6.csv")
    .groupby(["Sex", "Pclass"])["Age"]
    .median()
    .to_dict()
)
artifact["age_medians"] = {f"{k[0]}_{k[1]}": float(v) for k, v in age_medians.items()}

with open("titanic_model.pkl", "wb") as f:
    pickle.dump(artifact, f)

print("Model zapisany do titanic_model.pkl")
print(f"Cechy: {feature_columns}")
print(f"Mediany wieku (Sex_Pclass): {artifact['age_medians']}")
print(f"Fare clip: [{fare_lower:.2f}, {fare_upper:.2f}]")
