label        C    E    I    L    O    U
person                                 
nusantara  150  150  150  151  150  150
PERINGATAN: hanya 1 orang. Akurasi cenderung terlalu optimis.
RandomForest: akurasi uji = 1.000
/Users/imanuelnusantara/Documents/bootcamp/ai-engineering-14-final-project/.venv/lib/python3.12/site-packages/sklearn/svm/_base.py:236: FutureWarning: The `probability` parameter was deprecated in 1.9 and will be removed in version 1.11. Use `CalibratedClassifierCV(SVC(), ensemble=False)` instead of `SVC(probability=True)`
  warnings.warn(
SVM: akurasi uji = 1.000

Model terbaik: RandomForest
              precision    recall  f1-score   support

           C       1.00      1.00      1.00        30
           E       1.00      1.00      1.00        30
           I       1.00      1.00      1.00        30
           L       1.00      1.00      1.00        31
           O       1.00      1.00      1.00        30
           U       1.00      1.00      1.00        30

    accuracy                           1.00       181
   macro avg       1.00      1.00      1.00       181
weighted avg       1.00      1.00      1.00       181

Model tersimpan di models/sign_model.joblib


RandomForest 1.000 dan SVM 1.000 (split acak, 1 orang, 181 sampel uji), plus catatan bahwa angka ini optimis