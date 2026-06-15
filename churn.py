import pandas as pd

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
from sklearn.model_selection import train_test_split

X = df.drop(columns=["Churn"])  # features
y = df["Churn"]                 # target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])

# ── Step 5: Train Models ───────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
print("Logistic Regression trained ✓")

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
print("Random Forest trained ✓")