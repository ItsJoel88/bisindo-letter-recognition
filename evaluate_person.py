"""Evaluasi per orang: latih pada satu orang, uji pada orang lain.

Asumsi: data/landmarks.csv punya kolom 'label' dan 'person', dan semua kolom
angka lainnya adalah fitur landmark. Skrip ini tidak menimpa model di models/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("data/landmarks.csv")
features = df.drop(columns=["label", "person"]).select_dtypes("number").columns
print(f"Jumlah fitur: {len(features)}")
print(pd.crosstab(df["person"], df["label"]))

people = sorted(df["person"].unique())
if len(people) < 2:
    raise SystemExit("Baru ada data satu orang. Rekam data orang lain dulu.")

Path("reports").mkdir(exist_ok=True)
models = {
    "RandomForest": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM": lambda: make_pipeline(StandardScaler(), SVC()),
}

for train_person in people:
    train = df[df["person"] == train_person]
    for test_person in people:
        if test_person == train_person:
            continue
        test = df[df["person"] == test_person]
        for name, make in models.items():
            pred = make().fit(train[features], train["label"]).predict(test[features])
            acc = accuracy_score(test["label"], pred)
            title = f"{name}: latih {train_person}, uji {test_person}"
            print(f"\n{title} -> akurasi {acc:.3f}")
            print(classification_report(test["label"], pred, zero_division=0))
            ConfusionMatrixDisplay.from_predictions(test["label"], pred)
            plt.title(title)
            plt.savefig(f"reports/cm_{name}_{train_person}_ke_{test_person}.png", bbox_inches="tight")
            plt.close()