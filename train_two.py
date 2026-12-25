import joblib
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURES = [f"f{i}" for i in range(84)]
df = pd.read_csv("data/landmarks_two.csv")
print(pd.crosstab(df["person"], df["label"]))


def make():
    return make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))


people = df["person"].unique()
if len(people) < 2:
    print("Baru satu orang: tidak ada evaluasi antar orang.")
else:
    for test_person in people:
        train, test = df[df["person"] != test_person], df[df["person"] == test_person]
        pred = make().fit(train[FEATURES].values, train["label"]).predict(test[FEATURES].values)
        print(f"\nDiuji pada {test_person}")
        print(classification_report(test["label"], pred, zero_division=0))

joblib.dump(make().fit(df[FEATURES].values, df["label"]), "models/sign_model_two.joblib")
print("Model tersimpan di models/sign_model_two.joblib")