import json
import time
import joblib
import warnings
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src.config import *
from src.preprocessing import load_dataset
from src.firefly import ImprovedFireflyAlgorithm

warnings.filterwarnings("ignore")

def main():
    print(LINE)
    print("IFA-SVM Chinese News Classification")
    print(LINE)
    start = time.time()

    # LOAD DATASET
    df = load_dataset()
    X = df["text"]
    y = df["label"]
    print("\nTotal Dataset :", len(df))
    print(df.head())

    # LABEL ENCODING
    print(LINE)
    print("Encoding Label...")
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)
    joblib.dump(encoder, LABEL_ENCODER_FILE)
    print("Jumlah kelas :", len(encoder.classes_))
    print("Class :", list(encoder.classes_))

    # TRAIN TEST SPLIT
    print(LINE)
    print("Split Dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print("\nTrain :", len(X_train))
    print("Test  :", len(X_test))

    # TF-IDF
    print(LINE)
    print("TF-IDF Feature Extraction...")
    tfidf = TfidfVectorizer(
        max_features=4000, ngram_range=(1, 2), min_df=MIN_DF, max_df=MAX_DF
    )
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    joblib.dump(tfidf, TFIDF_FILE)
    print("\nJumlah fitur TF-IDF :", X_train_tfidf.shape[1])

    # INFORMATION GAIN
    print(LINE)
    print("Feature Selection (Information Gain)...")
    ig_scores = mutual_info_classif(X_train_tfidf, y_train, random_state=RANDOM_STATE)
    top_features = np.argsort(ig_scores)[::-1][:2000]
    X_train = X_train_tfidf[:, top_features]
    X_test = X_test_tfidf[:, top_features]
    joblib.dump(top_features, SELECTOR_FILE)
    print("\nFitur TF-IDF Awal       :", X_train_tfidf.shape[1])
    print("Fitur Setelah IG       :", X_train.shape[1])
    print("\nInformation Gain selesai.")

    # STANDARD SVM
    print(LINE)
    print("Training Standard SVM...")
    svm = SVC(kernel="rbf", C=1.0, gamma=0.001, random_state=16)
    svm.fit(X_train, y_train)
    y_pred = svm.predict(X_test)
    svm_acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy : {svm_acc*100:.2f}%")
    print(LINE)
    print("Classification Report")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))
    print(LINE)
    print("Confusion Matrix")
    print(confusion_matrix(y_test, y_pred))
    
    baseline_result = {"accuracy": float(svm_acc), "C": "default", "gamma": "scale"}
    joblib.dump(svm, SVM_MODEL_FILE)

    # FIREFLY ALGORITHM
    print(LINE)
    print("Membuat Subset Optimasi...")
    N_OPT = 500
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(X_train.shape[0], size=N_OPT, replace=False)
    X_opt = X_train[idx]
    y_opt = y_train[idx]
    print("Jumlah data optimasi :", len(y_opt))

    # FA OPTIMIZATION
    print(LINE)
    print("FA Optimasi Parameter SVM...")
    fa_start = time.time()
    fa = ImprovedFireflyAlgorithm()
    best_c_fa, best_g_fa, best_acc_fa = fa.optimize(
        X_opt, y_opt, mode="FA", verbose=True
    )
    fa_time = time.time() - fa_start
    print(LINE)
    print(f"✓ FA selesai: {fa_time:.1f}s | C={best_c_fa:.6f} | γ={best_g_fa:.6f} | CV={best_acc_fa*100:.2f}%")

    # TRAIN FA MODEL
    fa_model = SVC(kernel="rbf", C=best_c_fa, gamma=best_g_fa, random_state=RANDOM_STATE)
    fa_model.fit(X_train, y_train)
    joblib.dump(fa_model, FA_MODEL_FILE)
    fa_pred = fa_model.predict(X_test)
    fa_acc = accuracy_score(y_test, fa_pred)
    print(f"\nFA Test Accuracy : {fa_acc*100:.2f}%")

    # IFA OPTIMIZATION
    print(LINE)
    print("IFA Optimasi Parameter SVM...")
    ifa_start = time.time()
    ifa = ImprovedFireflyAlgorithm()
    best_c_ifa, best_g_ifa, best_acc_ifa = ifa.optimize(
        X_opt, y_opt, mode="IFA", verbose=True
    )
    ifa_time = time.time() - ifa_start
    print(LINE)
    print(f"✓ IFA selesai: {ifa_time:.1f}s | C={best_c_ifa:.6f} | γ={best_g_ifa:.6f} | CV={best_acc_ifa*100:.2f}%")

    # TRAIN IFA MODEL
    ifa_model = SVC(kernel="rbf", C=best_c_ifa, gamma=best_g_ifa, random_state=RANDOM_STATE)
    ifa_model.fit(X_train, y_train)
    joblib.dump(ifa_model, IFA_MODEL_FILE)
    ifa_pred = ifa_model.predict(X_test)
    ifa_acc = accuracy_score(y_test, ifa_pred)
    print(f"\nIFA Test Accuracy : {ifa_acc*100:.2f}%")

    # COMPARISON
    print(LINE)
    print("Perbandingan Model")
    print(f"Standard SVM : {svm_acc*100:.2f}%")
    print(f"FA-SVM       : {fa_acc*100:.2f}%")
    print(f"IFA-SVM      : {ifa_acc*100:.2f}%")
    print(LINE)
    print("Perbandingan Waktu Optimasi")
    print(f"FA Running Time  : {fa_time:.2f} detik")
    print(f"IFA Running Time : {ifa_time:.2f} detik")
    if ifa_time > 0:
        print(f"Speed Up         : {fa_time/ifa_time:.2f}x")

    # SAVE BEST PARAMETER
    best_params = {
        "FA": {"C": float(best_c_fa), "gamma": float(best_g_fa)},
        "IFA": {"C": float(best_c_ifa), "gamma": float(best_g_ifa)}
    }
    with open(BEST_PARAMS_FILE, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)

    # SAVE METRICS
    metrics = {
        "Standard_SVM": float(svm_acc),
        "FA_SVM": float(fa_acc),
        "IFA_SVM": float(ifa_acc),
        "FA_Time": float(fa_time),
        "IFA_Time": float(ifa_time)
    }
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print(LINE)
    print("Semua model berhasil disimpan.")
    print("Folder :", MODELS_DIR)
    end = time.time()
    print(f"\nTotal Running Time : {(end-start):.2f} detik")
    print(LINE)

if __name__ == "__main__":
    main()