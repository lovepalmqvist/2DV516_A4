import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from ucimlrepo import fetch_ucirepo

# Taken from Ex1andEx2.py
# Function to perform k-means clustering with multiple initializations.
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


# Plots the clusters
def plot_clusters(X, labels, title):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', s=50)
    plt.title(title)
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar()
    plt.show()

# Load the datasets.
predict_students_dropout_and_academic_success = fetch_ucirepo(id=697)
rice_cammeo_and_osmancik = fetch_ucirepo(id=545)
contraceptive_method_choice = fetch_ucirepo(id=30) 

datasets = {
    'predict_students_dropout_and_academic_success': predict_students_dropout_and_academic_success,
    'contraceptive_method_choice': contraceptive_method_choice,
    'rice_cammeo_and_osmancik': rice_cammeo_and_osmancik
}

# Function to plot the 3x3 matrix
def plot_comparison_matrix(datasets):
    fig, axs = plt.subplots(3, 3, figsize=(15, 15))
    clustering_techniques = {
        'Bisecting k-Means': lambda X, k: bkmeans(X, k),
        'Classic k-Means': lambda X, k: kmeans(X, k)[0],
        'Hierarchical Clustering': lambda X, k: AgglomerativeClustering(n_clusters=k).fit_predict(X)
    }

    # Fetch the features and targets, and standardize the features.
    for i, (dataset_name, dataset) in enumerate(datasets.items()):
        X = dataset.data.features
        y = dataset.data.targets
        
        X = StandardScaler().fit_transform(X)
        k = 3 # Number of clusters desired
        
        for j, (technique_name, technique) in enumerate(clustering_techniques.items()):
            labels = technique(X, k)
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X)
            axs[i, j].scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', s=10)
            if i == 0:
                axs[i, j].set_title(technique_name)
            if j == 0:
                axs[i, j].set_ylabel(dataset_name)
    
    plt.tight_layout()
    plt.show()

plot_comparison_matrix(datasets)

# The best clustering technique for the dataset 'predict_students_dropout_and_academic_success' is I'd say bisecting k-means and classic k-means.
# The clusters are more distinct and clear compared to hierarchical clustering which got a few points wrong. The clusters for this dataset are quite well separated,
# with the exception of a few points that are in the wrong cluster for hierarchical clustering.
# For the dataset 'contraceptive_method_choice' I'd say classic kmeans is the best. As it got the fewest points wrong compared to the other two and the clusters are quite well separated.
# For the dataset 'rice_cammeo_and_osmancik' I'd say bisecting k-means and classic kmeans is the best. The clusters are more distinct and clear compared to hierarchical clustering which
# looks a little iffy in the middle of the plot where the clusters sort of overlaps. All in all hierarchical clustering definitely seems like the hardest technique to seperate, while
# bisecting k-means and classic k-means are quite similar in performance.