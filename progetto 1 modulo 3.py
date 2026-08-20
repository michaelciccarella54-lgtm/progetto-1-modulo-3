import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
# 1. DATA EXPLORATION & PREPROCESSING
# Caricamento del dataset iris
iris = load_iris()
X = pd.DataFrame(data=iris.data, columns=iris.feature_names)
print("\n=== PRIME 5 RIGHE DEL DATASET ===")
print(X.head())
print("\n=== INFORMAZIONI DATASET ===")
print(X.info())
print("\n=== ANALISI DESCRITTIVA ===")
print(X.describe())
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\n=== STANDARDIZZAZIONE COMPLETATA ===")
print("Media:", X_scaled.mean(axis=0))
print("Deviazione standard:", X_scaled.std(axis=0))
# 2. STIMA DI K CON DBSCAN
from sklearn.cluster import DBSCAN
import numpy as np
print("\n=== DBSCAN ===")
eps_values = [0.35, 0.45, 0.55]
min_samples = 5
for eps in eps_values:
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_scaled)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = np.sum(labels == -1)
    print(f"\neps: {eps}")
    print(f"Numero di cluster: {n_clusters}")
    print(f"Punti rumorosi: {n_noise}")
# Con eps = 0.45 DBSCAN identifica 3 cluster
# Il risultato è coerente con l Elbow Method, che suggerisce K = 3
# 3. STIMA DI K CON ELBOW METHOD
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
print("\n=== ELBOW METHOD ===")
inertia_values = []
k_values = range(1, 11)
for k in k_values:
    kMeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kMeans.fit(X_scaled)
    inertia_values.append(kMeans.inertia_)
    print(f"K ={k}, Inertia={kMeans.inertia_:.2f}")
plt.figure(figsize=(8, 5))
plt.plot(k_values, inertia_values, marker='o')
plt.xlabel('Numero di cluster (K)')
plt.ylabel('Inertia / WCSS')
plt.title("Elbow Method")
plt.xticks(range(1, 11))
plt.grid()
plt.axvline(x=3, color='r', linestyle='--', label='K scelto = 3')
plt.legend()
plt.show()
# 4. APPLICAZIONE FINALE & VISUALIZZAZIONE
from sklearn.metrics import silhouette_score
print("\n=== K-MEANS FINALE===")
k_finale = 3
kMeans_finale = KMeans(n_clusters=k_finale, random_state=42, n_init=10)
labels_finali = kMeans_finale.fit_predict(X_scaled)
silhouette = silhouette_score(X_scaled, labels_finali)
print(f"Numero di cluster scelto: {k_finale}")
print(f"Silhouette Score: {silhouette:.4f}")
centroidi = kMeans_finale.cluster_centers_
plt.figure(figsize=(8, 5))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels_finali, cmap='viridis', alpha=0.6, label='Dati')
plt.scatter(centroidi[:, 0], centroidi[:, 1], marker='X', s=250, c='red', edgecolor='black', label='Centroidi')
plt.xlabel("Sepal length (standardizzata)")
plt.ylabel("Sepal width (standardizzata)")
plt.title("K-Means finale con K=3")
plt.legend()
plt.grid()
plt.show()
