# ============================================================
# PROJECT KLASIFIKASI - DECISION TREE
# Kriteria 5: Membangun Model Klasifikasi
# ============================================================

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# PATH OUTPUT - Otomatis menyesuaikan lokasi script
# ============================================================
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "decision_tree_model.h5")
VIZ_PATH   = os.path.join(BASE_DIR, "decision_tree_visualization.png")

print("=" * 60)
print("   PROJECT KLASIFIKASI - DECISION TREE")
print("=" * 60)
print(f"\n   Folder output : {BASE_DIR}")

# ============================================================
# 1. LOAD & PERSIAPAN DATASET
# ============================================================
print("\n[1] Memuat Dataset...")

iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target
df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print(f"    Jumlah data   : {len(df)} baris")
print(f"    Jumlah fitur  : {len(iris.feature_names)} fitur")
print(f"    Kelas target  : {list(iris.target_names)}")
print("\n    5 Data Pertama:")
print(df.head())

# ============================================================
# 2. PERSIAPAN FITUR DAN LABEL
# ============================================================
print("\n[2] Mempersiapkan Fitur & Label...")

X = df[iris.feature_names]
y = df['target']

print(f"    Shape X : {X.shape}")
print(f"    Shape y : {y.shape}")

# ============================================================
# 3. PEMBAGIAN DATASET - train_test_split()
# ============================================================
print("\n[3] Membagi Dataset dengan train_test_split()...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"    Data Training : {X_train.shape[0]} sampel")
print(f"    Data Testing  : {X_test.shape[0]} sampel")

# ============================================================
# 4. MEMBANGUN MODEL DECISION TREE
# ============================================================
print("\n[4] Membangun Model Decision Tree...")

model = DecisionTreeClassifier(
    max_depth=4,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X_train, y_train)
print("    Model berhasil dilatih!")

# ============================================================
# 5. EVALUASI MODEL
# ============================================================
print("\n[5] Evaluasi Model...")

y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n    Akurasi Model : {accuracy * 100:.2f}%")
print("\n    Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
print("    Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ============================================================
# 6. VISUALISASI DECISION TREE
# ============================================================
print("\n[6] Menyimpan Visualisasi Decision Tree...")

plt.figure(figsize=(16, 8))
plot_tree(
    model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Decision Tree - Iris Classification", fontsize=14)
plt.tight_layout()
plt.savefig(VIZ_PATH, dpi=150, bbox_inches='tight')
plt.close()
print(f"    Visualisasi disimpan: {VIZ_PATH}")

# ============================================================
# 7. SIMPAN MODEL - joblib.dump()
# ============================================================
print("\n[7] Menyimpan Model dengan joblib.dump()...")

joblib.dump(model, MODEL_PATH)
print(f"    Model disimpan: {MODEL_PATH}")

# ============================================================
# 8. VERIFIKASI MODEL
# ============================================================
print("\n[8] Verifikasi Model yang Disimpan...")

loaded_model = joblib.load(MODEL_PATH)
verify_acc   = accuracy_score(y_test, loaded_model.predict(X_test))
print(f"    Akurasi setelah load : {verify_acc * 100:.2f}%")
print("    Model berhasil diverifikasi!")

print("\n" + "=" * 60)
print("   SELESAI! Semua file berhasil dibuat.")
print("=" * 60)
print(f"\n   File Output (di folder yang sama dengan script):")
print(f"   - decision_tree_model.h5")
print(f"   - decision_tree_visualization.png")
print("=" * 60)