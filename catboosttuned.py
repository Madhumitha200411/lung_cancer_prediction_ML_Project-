# Step 1: Imports
import pandas as pd
import numpy as np
import optuna
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay
from imblearn.over_sampling import SMOTE
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

#  Step 2: Load & Preprocess
df = pd.read_csv("survey lung cancer.csv")
df.drop_duplicates(inplace=True)
df.columns = df.columns.str.strip().str.upper().str.replace(" ", "_", regex=False)
df["GENDER"] = df["GENDER"].map({"M": 1, "F": 0})
df["LUNG_CANCER"] = df["LUNG_CANCER"].map({"YES": 1, "NO": 0})

for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].map({"YES": 1, "NO": 0})

#  Step 3: EDA
plt.figure(figsize=(10, 5))
sns.histplot(df["AGE"], bins=20, kde=True, color='teal')
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(x="GENDER", data=df, palette="Set2")
plt.title("Gender Distribution")
plt.xticks([0, 1], labels=["Female", "Male"])
plt.ylabel("Count")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

#  Step 4: Feature Engineering
symptom_cols = df.columns.difference(["GENDER", "AGE", "LUNG_CANCER"])
df["SYMPTOM_SCORE"] = df[symptom_cols].sum(axis=1)

# Step 5: Train/Test Split with SMOTE
X = df.drop("LUNG_CANCER", axis=1)
y = df["LUNG_CANCER"]

sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
)

# Step 6: Optuna Tuning
def objective(trial):
    params = {
        'depth': trial.suggest_int('depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'iterations': trial.suggest_int('iterations', 100, 500),
        'random_state': 42,
        'verbose': 0
    }
    model = CatBoostClassifier(**params)
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    return roc_auc_score(y_test, y_proba)

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)

#  Step 7: Train CatBoost with Best Params
cat_model = CatBoostClassifier(**study.best_params, random_state=42, verbose=0)
cat_model.fit(X_train, y_train)
y_proba_cat = cat_model.predict_proba(X_test)[:, 1]
y_pred_cat = (y_proba_cat > 0.5).astype(int)

print("\nCatBoost Tuned Model Report:")
print(classification_report(y_test, y_pred_cat))
print("Accuracy:", accuracy_score(y_test, y_pred_cat))
print("ROC AUC:", roc_auc_score(y_test, y_proba_cat))

# Step 8: Confusion Matrix
disp = ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_cat), display_labels=["No Cancer", "Cancer"])
disp.plot(cmap="Blues", values_format='d')
plt.title("Confusion Matrix - CatBoost Tuned")
plt.show()

# Step 9: ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_proba_cat)
auc = roc_auc_score(y_test, y_proba_cat)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"CatBoost Tuned (AUC = {auc:.2f})", color='blue', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - CatBoost Tuned")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.show()

#  Step 10: SHAP
explainer = shap.TreeExplainer(cat_model)
shap_values = explainer.shap_values(X_test)

print("\nSHAP Summary Plot (Bar):")
shap.summary_plot(shap_values, X_test, plot_type="bar")
shap.summary_plot(shap_values, X_test)