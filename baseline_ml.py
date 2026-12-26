import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset generated from the 10 PixelSense Studios images
df = pd.read_csv("outputs/baseline_log.csv")
df["width"] = df["dimensions"].str.split("x").str[0].astype(int)
df["height"] = df["dimensions"].str.split("x").str[1].astype(int)
df["category"] = df["filename"].apply(lambda x: "portrait" if "portrait" in x else "product")

# 2. Handle nulls (verify & fill if any)
null_counts = df.isnull().sum().to_dict()
df = df.fillna(df.median(numeric_only=True))

# 3. Define features & target
num_features = ["file_kb", "width", "height", "processing_sec", "output_kb"]
cat_features = ["mode"]
X = df[num_features + cat_features]
y = df["category"]

# 4. Preprocessing pipeline (normalize numeric + encode categorical)
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
])

# 5. Train/test split + baseline Logistic Regression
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

print("Null counts before cleaning:", null_counts)
print(f"Dataset shape: {df.shape} | Class distribution: {y.value_counts().to_dict()}")
print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
print(f"Baseline Logistic Regression Accuracy: {acc:.2%}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# Save cleaned dataset
df.to_csv("outputs/cleaned_dataset.csv", index=False)
