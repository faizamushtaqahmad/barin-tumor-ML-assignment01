import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

IMG_SIZE = (64, 64)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR  = os.path.join(BASE_DIR, 'Brain Tumor', 'Brain Tumor')
CSV1     = os.path.join(BASE_DIR, 'Brain Tumor.csv')   # has 'Class' label
CSV2     = os.path.join(BASE_DIR, 'bt_dataset_t3.csv') # has 'Target' label

# ── 1. Load & merge both CSVs ──────────────────────────────────────────────
print("Loading CSV files...")
df1 = pd.read_csv(CSV1)
df2 = pd.read_csv(CSV2)

# Normalise label column name
df1 = df1.rename(columns={'Class': 'Label'})
df2 = df2.rename(columns={'Target': 'Label'})

# Merge on Image column (inner join keeps only rows present in both)
df = pd.merge(df1, df2, on='Image', suffixes=('_csv1', '_csv2'))

# Resolve duplicate label — both should agree; use csv1's label
df['Label'] = df['Label_csv1'].astype(int)
df = df.drop(columns=['Label_csv1', 'Label_csv2'])
df = df.dropna(subset=['Label'])

print(f"Merged dataset: {len(df)} samples | Tumor: {df['Label'].sum()} | No Tumor: {(df['Label']==0).sum()}")

# ── 2. Build CSV feature matrix (drop non-numeric / id cols) ──────────────
drop_cols = ['Image', 'Label']
csv_features = df.drop(columns=drop_cols).select_dtypes(include=[np.number])
csv_features = csv_features.fillna(0).replace([np.inf, -np.inf], 0)
print(f"CSV features per sample: {csv_features.shape[1]}")

# ── 3. Load images → flatten pixels ───────────────────────────────────────
print("Loading images...")
X_img, X_csv, y_labels = [], [], []

for _, row in df.iterrows():
    img_path = os.path.join(IMG_DIR, row['Image'] + '.jpg')
    if not os.path.exists(img_path):
        continue
    try:
        img = Image.open(img_path).convert('L').resize(IMG_SIZE)
        pixels = np.array(img).flatten() / 255.0
        X_img.append(pixels)
        X_csv.append(csv_features.loc[row.name].values)
        y_labels.append(int(row['Label']))
    except Exception:
        pass

X_img  = np.array(X_img)
X_csv  = np.array(X_csv)
y      = np.array(y_labels)

# ── 4. Combine image pixels + CSV features ────────────────────────────────
X = np.hstack([X_img, X_csv])
print(f"Loaded {len(X)} samples | Total features: {X.shape[1]}")
print(f"Tumor: {y.sum()} | No Tumor: {(y==0).sum()}")

# ── 5. Train / test split ─────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ── 6. Scale ──────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 7. Train Logistic Regression ──────────────────────────────────────────
print("\nTraining Logistic Regression...")
model = LogisticRegression(max_iter=2000, C=1.0, solver='saga',
                           n_jobs=-1, random_state=42)
model.fit(X_train_s, y_train)

# ── 8. Evaluate ───────────────────────────────────────────────────────────
y_pred = model.predict(X_test_s)
acc    = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Tumor', 'Tumor']))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ── 9. Save artefacts ─────────────────────────────────────────────────────
os.makedirs('model', exist_ok=True)
joblib.dump(model,  'model/logistic_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')

# Save CSV feature column names so app.py can replicate the same feature order
joblib.dump(list(csv_features.columns), 'model/csv_feature_cols.pkl')

print("\nSaved: model/logistic_model.pkl")
print("Saved: model/scaler.pkl")
print("Saved: model/csv_feature_cols.pkl")
print("\nDone.")
