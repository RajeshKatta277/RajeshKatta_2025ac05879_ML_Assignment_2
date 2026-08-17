import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
import joblib
import os

# -------------------- 1. Load Dataset with explicit separator --------------------
def read_csv_robust(file_path):
    # First attempt with comma
    df = pd.read_csv(file_path, sep=',', engine='python', encoding='utf-8-sig')
    if len(df.columns) == 1:
        df = pd.read_csv(file_path, sep=';', engine='python', encoding='utf-8-sig')
    if len(df.columns) == 1:
        raise ValueError("Could not parse CSV: only one column found. Check delimiter.")
    df.columns = df.columns.str.strip()
    return df

df = read_csv_robust('bank.csv')
print("Columns in dataset:", df.columns.tolist())

# -------------------- 2. Identify target column --------------------
target_candidates = ['deposit', 'y', 'target', 'subscribed', 'response']
target_col = None
for col in target_candidates:
    if col in df.columns:
        target_col = col
        break

if target_col is None:
    raise ValueError("Could not find target column. Please specify manually.")

print(f"Using '{target_col}' as target column.")

# -------------------- 3. Convert target to binary (robust) --------------------
# If target is string, map 'yes' -> 1, 'no' -> 0; else convert to int
if pd.api.types.is_string_dtype(df[target_col]):
    # Map known patterns
    df[target_col] = df[target_col].map(lambda x: 1 if str(x).lower() in ['yes', 'y', '1', 'true'] else 0)
else:
    # Assume numeric, convert to int
    df[target_col] = df[target_col].astype(int)

# Verify conversion
print(f"Target unique values after conversion: {df[target_col].unique()}")

# -------------------- 4. Encode categorical features --------------------
categorical_cols = df.select_dtypes(include=['object', 'string']).columns.tolist()
if target_col in categorical_cols:
    categorical_cols.remove(target_col)

le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

# Separate features and target
X = df.drop(target_col, axis=1)
y = df[target_col]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save preprocessing objects
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(X_test, 'X_test.pkl')
joblib.dump(y_test, 'y_test.pkl')
joblib.dump(le_dict, 'label_encoders.pkl')
joblib.dump(target_col, 'target_col.pkl')

# -------------------- 5. Define Models --------------------
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

# -------------------- 6. Train & Evaluate --------------------
results = {}
os.makedirs('models', exist_ok=True)

for name, model in models.items():
    print(f"\nTraining {name}...")
    if name in ['Logistic Regression', 'KNN']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)

    results[name] = {
        'Accuracy': acc,
        'AUC': auc,
        'Precision': prec,
        'Recall': rec,
        'F1': f1,
        'MCC': mcc
    }
    joblib.dump(model, f'models/{name.lower().replace(" ", "_")}.pkl')
    print(f"  -> Saved {name}")

# -------------------- 7. Print Results --------------------
print("\n" + "="*60)
print("MODEL PERFORMANCE COMPARISON")
print("="*60)
for name, metrics in results.items():
    print(f"\n{name}:")
    for m, v in metrics.items():
        print(f"  {m}: {v:.4f}")

# Save to CSV
pd.DataFrame(results).T.to_csv('model_performance.csv')
print("\nPerformance saved to model_performance.csv")