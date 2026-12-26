import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load the 50-row dataset from Week 1
df = pd.read_csv("outputs/dataset_50_augmented.csv")
df = df.fillna(df.median(numeric_only=True))

# Check "Processes 50 test images" acceptance criterion
df["bg_removed_ok"] = df["output_kb"] > 0
processed_count = len(df)
success_count = int(df["bg_removed_ok"].sum())
success_rate = (success_count / processed_count) * 100

num_features = ["file_kb", "width", "height", "processing_sec", "output_kb"]
cat_features = ["mode", "source_type"]
X = df[num_features + cat_features]
y = df["category"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# 2. Compare Week 1 Baseline (Logistic Regression) vs Week 2 Primary (Random Forest)
lr_pipe = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(random_state=42, class_weight="balanced")),
])
lr_pipe.fit(X_train, y_train)
lr_pred = lr_pipe.predict(X_test)

rf_pipe = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")),
])
rf_pipe.fit(X_train, y_train)
rf_pred = rf_pipe.predict(X_test)

# 3. Print exact metrics
print("=== 50-Image Acceptance Criterion Check ===")
print(f"Processed: {processed_count}/50 | Valid outputs (>0 KB): {success_count}/50 ({success_rate:.1f}%)")

print("\n=== Baseline Logistic Regression (Weighted) ===")
print(f"Accuracy:  {accuracy_score(y_test, lr_pred):.2%}")
print(f"Precision: {precision_score(y_test, lr_pred, average='weighted', zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, lr_pred, average='weighted', zero_division=0):.4f}")
print(f"F1 Score:  {f1_score(y_test, lr_pred, average='weighted', zero_division=0):.4f}")

print("\n=== Primary Random Forest v2 (Weighted) ===")
print(f"Accuracy:  {accuracy_score(y_test, rf_pred):.2%}")
print(f"Precision: {precision_score(y_test, rf_pred, average='weighted', zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, rf_pred, average='weighted', zero_division=0):.4f}")
print(f"F1 Score:  {f1_score(y_test, rf_pred, average='weighted', zero_division=0):.4f}")
print("\nClassification Report (Random Forest v2):\n", classification_report(y_test, rf_pred, zero_division=0))

# 4. Plot & save Confusion Matrix
cm = confusion_matrix(y_test, rf_pred, labels=["portrait", "product"])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["portrait", "product"])
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Week 2 — Random Forest v2 Confusion Matrix (n=15 test)")
plt.tight_layout()
plt.savefig("outputs/week2_confusion_matrix.png", dpi=150)
plt.close()

# 5. Version the model artifact & log 50-image evidence
model_path = "models/pixelsense_rf_v2.joblib"
joblib.dump(rf_pipe, model_path)
df[["filename", "category", "file_kb", "output_kb", "processing_sec", "bg_removed_ok"]].to_csv(
    "outputs/week2_50_image_evidence.csv", index=False
)

print(f"\nSaved confusion matrix -> outputs/week2_confusion_matrix.png")
print(f"Saved model artifact  -> {model_path}")
print(f"Saved 50-image log    -> outputs/week2_50_image_evidence.csv")
