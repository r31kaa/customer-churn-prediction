import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix, classification_report

# ── Step 1: Load ──────────────────────────────────────
df = pd.read_csv(r"C:\Users\ADMIN\.cache\kagglehub\datasets\blastchar\telco-customer-churn\versions\1\WA_Fn-UseC_-Telco-Customer-Churn.csv")

print(df.shape)
print(df.head())
print(df.info())

# ── Step 2: Clean ─────────────────────────────────────
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print(df["TotalCharges"].isnull().sum())

df = df.dropna(subset=["TotalCharges"])
df = df.drop(columns=["customerID"])

print(df.shape)

# ── Step 3: Encode ────────────────────────────────────

# Convert target column: Yes = 1, No = 0
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Convert all other text columns to numbers automatically
df = pd.get_dummies(df, drop_first=True)

# Confirm result
print(df.shape)
print(df.head())

# ── Step 4: Split ─────────────────────────────────────
X = df.drop(columns=["Churn"])  # features
y = df["Churn"]                 # target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# ── Step 5: Train Models ───────────────────────────────
# Logistic Regression
lr_model = LogisticRegression(max_iter=2000)
lr_model.fit(X_train, y_train)
print("Logistic Regression trained ✓")

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
print("Random Forest trained ✓")

# ── Step 6: Evaluate ───────────────────────────────────
# Predictions
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

# F1 Scores
print("Logistic Regression F1:", f1_score(y_test, lr_pred))
print("Random Forest F1:      ", f1_score(y_test, rf_pred))

# Detailed breakdown
print("\n── Logistic Regression ──")
print(classification_report(y_test, lr_pred, target_names=["No Churn", "Churn"]))

print("\n── Random Forest ──")
print(classification_report(y_test, rf_pred, target_names=["No Churn", "Churn"]))

# Confusion Matrices
print("LR Confusion Matrix:\n", confusion_matrix(y_test, lr_pred))
print("RF Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))

# ── Step 7: Feature Importance ─────────────────────────
feature_names = df.drop(columns=["Churn"]).columns

# Random Forest importance
importances = rf_model.feature_importances_
feat_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values("Importance", ascending=False)

print(feat_df.head(10))

# Plot
feat_df.head(10).plot(kind="bar", x="Feature", y="Importance", legend=False)
plt.title("Top 10 Features for Churn")
plt.tight_layout()
plt.savefig("F:\\pypy3\\feature_importance.png")
print("Chart saved to F:\\pypy3\\feature_importance.png")