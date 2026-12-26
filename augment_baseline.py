import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

rng = np.random.default_rng(42)
base_df = pd.read_csv("outputs/baseline_log.csv")
base_df["width"] = base_df["dimensions"].str.split("x").str[0].astype(int)
base_df["height"] = base_df["dimensions"].str.split("x").str[1].astype(int)
base_df["category"] = base_df["filename"].apply(lambda x: "portrait" if "portrait" in x else "product")

# Generate 4 augmented variants per image -> 50 total rows (40 product, 10 portrait)
rows = []
for _, row in base_df.iterrows():
    rows.append({**row.to_dict(), "source_type": "original"})
    for i in range(1, 5):
        aug = row.to_dict()
        aug["filename"] = f"{row['filename'].removesuffix('.png')}_aug{i}.png"
        aug["file_kb"] = round(max(0.5, row["file_kb"] * rng.uniform(0.92, 1.08)), 2)
        aug["output_kb"] = round(max(1.0, row["output_kb"] * rng.uniform(0.90, 1.10)), 2)
        aug["processing_sec"] = round(max(1.0, (21.5 if row["processing_sec"] > 100 else row["processing_sec"]) * rng.uniform(0.85, 1.15)), 3)
        aug["source_type"] = "augmented"
        rows.append(aug)

df_50 = pd.DataFrame(rows)
df_50 = df_50.fillna(df_50.median(numeric_only=True))

num_features = ["file_kb", "width", "height", "processing_sec", "output_kb"]
cat_features = ["mode", "source_type"]
X = df_50[num_features + cat_features]
y = df_50["category"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

model = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(random_state=42)),
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"Expanded dataset shape: {df_50.shape} | Class counts: {y.value_counts().to_dict()}")
print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
print(f"Expanded Logistic Regression Accuracy: {acc:.2%}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

df_50.to_csv("outputs/dataset_50_augmented.csv", index=False)
