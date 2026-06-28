import os
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.model_selection import train_test_split

from src.preprocessing import load_dataset
from src.config import *

print("="*70)
print("GENERATING FIGURES")
print("="*70)

df = load_dataset()

X = df["text"]
y = df["label"]

encoder = joblib.load(LABEL_ENCODER_FILE)

y = encoder.transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

tfidf = joblib.load(TFIDF_FILE)
selector = joblib.load(SELECTOR_FILE)

X_test = tfidf.transform(X_test)
X_test = X_test[:, selector]

svm = joblib.load(SVM_MODEL_FILE)
fa = joblib.load(FA_MODEL_FILE)
ifa = joblib.load(IFA_MODEL_FILE)

svm_pred = svm.predict(X_test)
fa_pred = fa.predict(X_test)
ifa_pred = ifa.predict(X_test)

os.makedirs("results", exist_ok=True)

cm = confusion_matrix(y_test, svm_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
)

fig, ax = plt.subplots(figsize=(7,6))

disp.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

plt.title("Confusion Matrix Standard SVM")

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix_svm.png",
    dpi=300
)

plt.close()

cm = confusion_matrix(y_test, fa_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
)

fig, ax = plt.subplots(figsize=(7,6))

disp.plot(
    ax=ax,
    cmap="Oranges",
    colorbar=False
)

plt.title("Confusion Matrix FA-SVM")

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix_fa.png",
    dpi=300
)

plt.close()

cm = confusion_matrix(y_test, ifa_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
)

fig, ax = plt.subplots(figsize=(7,6))

disp.plot(
    ax=ax,
    cmap="Greens",
    colorbar=False
)

plt.title("Confusion Matrix IFA-SVM")

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix_ifa.png",
    dpi=300
)

plt.close()

with open(METRICS_FILE,"r",encoding="utf-8") as f:
    metrics=json.load(f)

model=[
    "Standard\nSVM",
    "FA-SVM",
    "IFA-SVM"
]

accuracy=[
    metrics["Standard_SVM"]*100,
    metrics["FA_SVM"]*100,
    metrics["IFA_SVM"]*100
]

plt.figure(figsize=(7,5))

bars=plt.bar(
    model,
    accuracy
)

plt.ylim(60,100)

plt.ylabel("Accuracy (%)")

plt.title("Comparison Accuracy")

for bar in bars:

    yval=bar.get_height()

    plt.text(
        bar.get_x()+bar.get_width()/2,
        yval+0.5,
        f"{yval:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    "results/model_accuracy.png",
    dpi=300
)

plt.close()

runtime=[
    metrics["FA_Time"],
    metrics["IFA_Time"]
]

model=[
    "FA-SVM",
    "IFA-SVM"
]

plt.figure(figsize=(6,5))

bars=plt.bar(
    model,
    runtime
)

plt.ylabel("Time (Second)")

plt.title("Optimization Time")

for bar in bars:

    yval=bar.get_height()

    plt.text(
        bar.get_x()+bar.get_width()/2,
        yval+0.5,
        f"{yval:.2f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    "results/running_time.png",
    dpi=300
)

plt.close()

print("="*70)
print("SEMUA GAMBAR BERHASIL DIBUAT")
print("="*70)

print("✓ confusion_matrix_svm.png")
print("✓ confusion_matrix_fa.png")
print("✓ confusion_matrix_ifa.png")
print("✓ model_accuracy.png")
print("✓ running_time.png")

print("\nLokasi:")
print(os.path.abspath("results"))