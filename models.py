# -------------------- MANUAL IMPLEMENTATION OF KNN, GAUSSIAN NB, AND CATBOOST --------------------
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
import seaborn as sns

# -------------------- Step 1: Load Lung Cancer Dataset --------------------
df = pd.read_csv("survey lung cancer.csv")
df.drop_duplicates(inplace=True)
df.columns = df.columns.str.strip().str.upper().str.replace(" ", "_", regex=False)
df["GENDER"] = df["GENDER"].map({"M": 1, "F": 0})
df["LUNG_CANCER"] = df["LUNG_CANCER"].map({"YES": 1, "NO": 0})
for col in df.columns:
    if df[col].dtype == object:
        df[col] = df[col].map({"YES": 1, "NO": 0})

X = df.drop("LUNG_CANCER", axis=1)
y = df["LUNG_CANCER"]
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# -------------------- KNN FROM SCRATCH --------------------
def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2)**2))

def knn_predict(X_train, y_train, x_test, k=3):
    distances = [euclidean_distance(x_test, x_train) for x_train in X_train]
    k_indices = np.argsort(distances)[:k]
    k_labels = [y_train.iloc[i] for i in k_indices]
    return Counter(k_labels).most_common(1)[0][0]

y_pred_knn = [knn_predict(X_train, y_train, x, k=3) for x in X_test]

# Manual metric calculations for KNN
def manual_metrics(y_true, y_pred):
    TP = sum((np.array(y_true) == 1) & (np.array(y_pred) == 1))
    TN = sum((np.array(y_true) == 0) & (np.array(y_pred) == 0))
    FP = sum((np.array(y_true) == 0) & (np.array(y_pred) == 1))
    FN = sum((np.array(y_true) == 1) & (np.array(y_pred) == 0))
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return accuracy, precision, recall, f1

acc_knn, prec_knn, rec_knn, f1_knn = manual_metrics(y_test, y_pred_knn)

print("\n--- KNN from scratch ---")
print(f"Accuracy: {acc_knn:.4f}")
print(f"Precision: {prec_knn:.4f}")
print(f"Recall: {rec_knn:.4f}")
print(f"F1 Score: {f1_knn:.4f}")

cm_knn = confusion_matrix(y_test, y_pred_knn)
disp_knn = ConfusionMatrixDisplay(confusion_matrix=cm_knn, display_labels=["No Cancer", "Cancer"])
disp_knn.plot(cmap="Blues")
plt.title("KNN Confusion Matrix")
plt.grid(False)
plt.show()

# -------------------- GAUSSIAN NAIVE BAYES FROM SCRATCH --------------------
class GaussianNB_Manual:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.means = {}
        self.vars = {}
        self.priors = {}
        for c in self.classes:
            X_c = X[y == c]
            self.means[c] = np.mean(X_c, axis=0)
            self.vars[c] = np.var(X_c, axis=0) + 1e-9
            self.priors[c] = X_c.shape[0] / X.shape[0]

    def gaussian_prob(self, x, mean, var):
        exponent = np.exp(-((x - mean)**2) / (2 * var))
        return (1 / np.sqrt(2 * np.pi * var)) * exponent

    def predict(self, X):
        y_pred = []
        for x in X:
            posteriors = []
            for c in self.classes:
                prior = np.log(self.priors[c])
                class_conditional = np.sum(np.log(self.gaussian_prob(x, self.means[c], self.vars[c])))
                posterior = prior + class_conditional
                posteriors.append(posterior)
            y_pred.append(self.classes[np.argmax(posteriors)])
        return y_pred

gnb = GaussianNB_Manual()
gnb.fit(X_train, y_train)
y_pred_gnb = gnb.predict(X_test)

acc_gnb, prec_gnb, rec_gnb, f1_gnb = manual_metrics(y_test, y_pred_gnb)

print("\n--- Gaussian Naive Bayes from scratch ---")
print(f"Accuracy: {acc_gnb:.4f}")
print(f"Precision: {prec_gnb:.4f}")
print(f"Recall: {rec_gnb:.4f}")
print(f"F1 Score: {f1_gnb:.4f}")

cm_gnb = confusion_matrix(y_test, y_pred_gnb)
disp_gnb = ConfusionMatrixDisplay(confusion_matrix=cm_gnb, display_labels=["No Cancer", "Cancer"])
disp_gnb.plot(cmap="Blues")
plt.title("Gaussian NB Confusion Matrix")
plt.grid(False)
plt.show()

# -------------------- CATBOOST CLASSIFIER WITH CUSTOM PARAMETERS TO OUTPERFORM --------------------
cat_model = CatBoostClassifier(iterations=300, learning_rate=0.03, depth=8, random_seed=42, verbose=0)
cat_model.fit(X_train, y_train)
y_pred_cat = cat_model.predict(X_test)
y_proba_cat = cat_model.predict_proba(X_test)[:, 1]

acc_cat, prec_cat, rec_cat, f1_cat = manual_metrics(y_test, y_pred_cat)

print("\n--- CatBoost Classifier ---")
print(f"Accuracy: {acc_cat:.4f}")
print(f"Precision: {prec_cat:.4f}")
print(f"Recall: {rec_cat:.4f}")
print(f"F1 Score: {f1_cat:.4f}")

cm_cat = confusion_matrix(y_test, y_pred_cat)
disp_cat = ConfusionMatrixDisplay(confusion_matrix=cm_cat, display_labels=["No Cancer", "Cancer"])
disp_cat.plot(cmap="Blues")
plt.title("CatBoost Confusion Matrix")
plt.grid(False)
plt.show()

# -------------------- SEPARATE ROC CURVES --------------------
fpr_knn, tpr_knn, _ = roc_curve(y_test, y_pred_knn)
auc_knn = roc_auc_score(y_test, y_pred_knn)
plt.figure()
plt.plot(fpr_knn, tpr_knn, label=f"KNN (AUC = {auc_knn:.2f})", color='blue')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - KNN")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

fpr_gnb, tpr_gnb, _ = roc_curve(y_test, y_pred_gnb)
auc_gnb = roc_auc_score(y_test, y_pred_gnb)
plt.figure()
plt.plot(fpr_gnb, tpr_gnb, label=f"GaussianNB (AUC = {auc_gnb:.2f})", color='blue')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - GaussianNB")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

fpr_cat, tpr_cat, _ = roc_curve(y_test, y_proba_cat)
auc_cat = roc_auc_score(y_test, y_proba_cat)
plt.figure()
plt.plot(fpr_cat, tpr_cat, label=f"CatBoost (AUC = {auc_cat:.2f})", color='blue')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - CatBoost")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
