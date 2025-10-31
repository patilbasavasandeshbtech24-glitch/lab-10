from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
import pandas as pd
from matplotlib import pyplot as plt

print("\n Part 1 \n")
dataset = load_digits()
print(dataset.keys())
print(dataset.data.shape)
print(dataset.target.shape)
print(dataset.target[:5])

plt.figure(figsize=(6,3))
plt.subplot(1,2,1)
plt.gray()
plt.matshow(dataset.data[0].reshape(8,8), fignum=False)
plt.title(f"Digit: {dataset.target[0]}")

plt.subplot(1,2,2)
plt.gray()
plt.matshow(dataset.data[9].reshape(8,8), fignum=False)
plt.title(f"Digit: {dataset.target[9]}")
plt.show()

df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
print(df.head())
print(df.describe())

X = df
y = dataset.target
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=30)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("Model Accuracy without PCA:", model.score(X_test, y_test))

pca = PCA(0.95)
X_pca = pca.fit_transform(X_scaled)
print("Number of Components (95% variance):", pca.n_components_)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)

X_train_pca, X_test_pca, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=30)
model_pca = LogisticRegression(max_iter=1000)
model_pca.fit(X_train_pca, y_train)
print("Model Accuracy with PCA (95% variance):", model_pca.score(X_test_pca, y_test))

pca_2 = PCA(n_components=2)
X_pca_2 = pca_2.fit_transform(X_scaled)
print("Shape after reducing to 2 components:", X_pca_2.shape)
print("Explained Variance Ratio (2 components):", pca_2.explained_variance_ratio_)

X_train_pca2, X_test_pca2, y_train, y_test = train_test_split(X_pca_2, y, test_size=0.2, random_state=30)
model_2 = LogisticRegression(max_iter=1000)
model_2.fit(X_train_pca2, y_train)
print("Model Accuracy with 2 PCA components:", model_2.score(X_test_pca2, y_test))

plt.figure(figsize=(8,6))
plt.scatter(X_pca_2[:,0], X_pca_2[:,1], c=y, cmap='tab10', s=15)
plt.title("PCA Projection (2 Components)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(label='Digit Label')
plt.show()

print("\n Part 2 \n")

import pandas as pd
import numpy as np
from scipy.stats import zscore
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

df = pd.read_csv("heart.csv")

numeric_cols = df.select_dtypes(include=np.number).columns
numeric_cols = [col for col in numeric_cols if col != 'HeartDisease']
z_scores = np.abs(zscore(df[numeric_cols]))
df_no_outliers = df[(z_scores < 3).all(axis=1)]

categorical_cols = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
le = LabelEncoder()
for col in categorical_cols:
    df_no_outliers.loc[:, col] = le.fit_transform(df_no_outliers[col])

X = df_no_outliers.drop("HeartDisease", axis=1)
y = df_no_outliers["HeartDisease"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

models = {
    "SVM": SVC(),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier()
}

accuracy_scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracy_scores[name] = acc
    print(f"{name}: {acc:.4f}")

pca = PCA(0.95)
X_pca = pca.fit_transform(X_scaled)

X_train_pca, X_test_pca, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

accuracy_scores_pca = {}
for name, model in models.items():
    model.fit(X_train_pca, y_train)
    y_pred = model.predict(X_test_pca)
    acc = accuracy_score(y_test, y_pred)
    accuracy_scores_pca[name] = acc
    print(f"{name}: {acc:.4f}")

for name in models.keys():
    print(f"{name}: Without PCA = {accuracy_scores[name]:.4f}, With PCA = {accuracy_scores_pca[name]:.4f}")
import matplotlib.pyplot as plt

pca_2 = PCA(n_components=2)
X_pca_2 = pca_2.fit_transform(X_scaled)

plt.figure(figsize=(8,6))
plt.scatter(X_pca_2[:,0], X_pca_2[:,1], c=y, cmap='coolwarm', s=30)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Heart Disease Dataset PCA 2D Projection")
plt.colorbar(label='HeartDisease')
plt.show()
