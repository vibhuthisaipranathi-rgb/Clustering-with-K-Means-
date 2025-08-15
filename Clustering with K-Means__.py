# Task 8: Clustering with K-Means

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# 1. Load dataset
# Replace 'Mall_Customers.csv' with your downloaded file name
df = pd.read_csv("Mall_Customers.csv")
print(df.head())

# Selecting features (e.g., Annual Income and Spending Score)
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Optional: PCA for dimensionality reduction (if more than 2 features)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# 2 & 3. Elbow Method to find optimal K
wcss = []
for i in range(2, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_pca)
    wcss.append(kmeans.inertia_)

plt.plot(range(2, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of clusters (K)")
plt.ylabel("WCSS")
plt.show()

# Choose K (for example, K=5 based on elbow)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
cluster_labels = kmeans.fit_predict(X_pca)

# 4. Visualize clusters
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='rainbow', s=50)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
            s=200, c='black', marker='X', label='Centroids')
plt.title("Customer Segments (K-Means)")
plt.xlabel("PCA Feature 1")
plt.ylabel("PCA Feature 2")
plt.legend()
plt.show()

# 5. Evaluate with Silhouette Score
score = silhouette_score(X_pca, cluster_labels)
print(f"Silhouette Score: {score:.3f}")