import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

# Fetch datasets.
dry_bean = fetch_ucirepo(id=602)
rice_cammeo_and_osmancik = fetch_ucirepo(id=545)
predict_students_dropout_and_academic_success = fetch_ucirepo(id=697)

# Extract features and targets.
X_bean = dry_bean.data.features
y_bean = dry_bean.data.targets

X_rice = rice_cammeo_and_osmancik.data.features
y_rice = rice_cammeo_and_osmancik.data.targets

X_academic = predict_students_dropout_and_academic_success.data.features
y_academic = predict_students_dropout_and_academic_success.data.targets

# Function to perform k-means clustering with multiple initializations
def kmeans(X, k, max_iters=100):
    n, _ = X.shape
    centroids = X[np.random.choice(n, k, replace=False)]
    for _ in range(max_iters):
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        new_centroids = np.array([X[labels == j].mean(axis=0) for j in range(k)])
        if np.all(centroids == new_centroids):
            break
        centroids = new_centroids
    return labels, centroids

# Function to calculate the sum of squared errors.
def sse(X, labels, centroids):
    return sum(np.linalg.norm(X[labels == j] - centroids[j]) ** 2 for j in range(len(centroids)))

# Function to perform bisecting k-means clustering.
def bkmeans(X, k, iter=10):
    n, _ = X.shape
    clusters = {0: X}
    for _ in range(k - 1):
        largest_cluster_key = max(clusters, key=lambda key: len(clusters[key]))
        largest_cluster = clusters.pop(largest_cluster_key)
        best_sse = float('inf')
        best_labels = None
        
        for _ in range(iter):
            labels, centroids = kmeans(largest_cluster, 2)
            current_sse = sse(largest_cluster, labels, centroids)
            if current_sse < best_sse:
                best_sse = current_sse
                best_labels = labels
        
        new_cluster_key = max(clusters.keys(), default=-1) + 1
        clusters[new_cluster_key] = largest_cluster[best_labels == 0]
        clusters[new_cluster_key + 1] = largest_cluster[best_labels == 1]

    labels = np.zeros(n, dtype=int)
    for _, (key, cluster) in enumerate(clusters.items()):
        for point in cluster:
            index = np.where((X == point).all(axis=1))[0][0]
            labels[index] = key
    return labels

# Standardize the features
scaler = StandardScaler()
X_scaled_bean = scaler.fit_transform(X_bean)
X_scaled_rice = scaler.fit_transform(X_rice)
X_scaled_academic = scaler.fit_transform(X_academic)

k = 3  # Number of clusters desired
iter = 10  # Number of iterations for each bisecting step

# Applies the bisecting k-means clustering.
cluster_indices_bean = bkmeans(X_scaled_bean, k, iter)
cluster_indices_rice = bkmeans(X_scaled_rice, k, iter)
cluster_indices_academic = bkmeans(X_scaled_academic, k, iter)

# Perform PCA to reduce dimensions to 2.
pca = PCA(n_components=2)
X_pca_bean = pca.fit_transform(X_scaled_bean)
X_pca_rice = pca.fit_transform(X_scaled_rice)
X_pca_academic = pca.fit_transform(X_scaled_academic)

# Plotting the clustering results.
plt.figure(figsize=(8, 6))
plt.scatter(X_pca_bean[:, 0], X_pca_bean[:, 1], c=cluster_indices_bean, cmap='viridis', marker='o', edgecolor='k', s=50)
plt.title('Bisecting k-Means Clustering Results for Beans Dataset')
plt.colorbar(label='Cluster Label')
plt.show()

plt.figure(figsize=(8, 6))
plt.scatter(X_pca_rice[:, 0], X_pca_rice[:, 1], c=cluster_indices_rice, cmap='viridis', marker='o', edgecolor='k', s=50)
plt.title('Bisecting k-Means Clustering Results for Rice Dataset')
plt.colorbar(label='Cluster Label')
plt.show()

plt.figure(figsize=(8, 6))
plt.scatter(X_pca_academic[:, 0], X_pca_academic[:, 1], c=cluster_indices_academic, cmap='viridis', marker='o', edgecolor='k', s=50)
plt.title('Bisecting k-Means Clustering Results for Academic Dataset')
plt.colorbar(label='Cluster Label')
plt.show()