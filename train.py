import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURES = [f"f{i}" for i in range(42)]

df = pd.read_csv("data/landmarks.csv")
print(df.groupby(["person", "label"]).size().unstack(fill_value=0))

persons = df["person"].unique()
if len(persons) >= 2:
    test_person = persons[-1]
    print(f"Data uji = orang: {test_person}")
    train_df, test_df = df[df["person"] != test_person], df[df["person"] == test_person]
else:
    print("PERINGATAN: hanya 1 orang. Akurasi cenderung terlalu optimis.")
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

X_train, y_train = train_df[FEATURES].values, train_df["label"].values
X_test, y_test = test_df[FEATURES].values, test_df["label"].values

models = {
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
}

best_name, best_acc = None, -1
for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name}: akurasi uji = {acc:.3f}")
    if acc > best_acc:
        best_name, best_acc = name, acc

best = models[best_name]
print(f"\nModel terbaik: {best_name}")
y_pred = best.predict(X_test)
print(classification_report(y_test, y_pred))

labels = sorted(df["label"].unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap="Blues")
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png", dpi=150)

best.fit(df[FEATURES].values, df["label"].values)
joblib.dump(best, "models/sign_model.joblib")
print("Model tersimpan di models/sign_model.joblib")
