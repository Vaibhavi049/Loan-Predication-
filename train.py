import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

print("Starting program...")

# ---------------- LOAD DATA ----------------
df = pd.read_csv('loan_approval_dataset.csv')
print("Dataset loaded successfully!")

# ---------------- CLEANING ----------------
df.columns = df.columns.str.strip()

# Drop unnecessary column
df = df.drop('loan_id', axis=1)

# Fix negative values
df['residential_assets_value'] = df['residential_assets_value'].apply(lambda x: max(x, 0))

# Clean categorical values
df['education'] = df['education'].str.strip()
df['self_employed'] = df['self_employed'].str.strip()
df['loan_status'] = df['loan_status'].str.strip()

# ---------------- ENCODING ----------------
from sklearn.preprocessing import LabelEncoder

le_education = LabelEncoder()
le_self_employed = LabelEncoder()
le_target = LabelEncoder()

df['education'] = le_education.fit_transform(df['education'])
df['self_employed'] = le_self_employed.fit_transform(df['self_employed'])
df['loan_status'] = le_target.fit_transform(df['loan_status'])

print("Preprocessing done!")

# ---------------- SPLIT ----------------
X = df.drop('loan_status', axis=1)
y = df['loan_status']

# 🔥 SAVE COLUMN ORDER (VERY IMPORTANT FIX)
joblib.dump(X.columns.tolist(), "columns.pkl")
joblib.dump(df, "dice_data.pkl")

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- MODEL ----------------
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)
print("Model training completed!")

# ---------------- SAVE MODEL ----------------
joblib.dump(model, "model.pkl")
joblib.dump({
    "education": le_education,
    "self_employed": le_self_employed,
    "target": le_target
}, "encoders.pkl")

print("Model, encoders, and column order saved successfully!")

# ---------------- EVALUATION ----------------
from sklearn.metrics import accuracy_score, confusion_matrix

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

# Save instead of blocking execution
plt.savefig("confusion_matrix.png")
plt.close()

print("Confusion matrix saved as image!")
print("Training completed successfully ✅")