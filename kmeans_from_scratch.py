
import numpy as np

class KMeansScratch:
    def __init__(self, k=3, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol

    def initialize_centroids(self, X):
        np.random.seed(42)
        random_indices = np.random.choice(len(X), self.k, replace=False)
        return X[random_indices]

    def assign_clusters(self, X, centroids):
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        return np.argmin(distances, axis=1)

    def update_centroids(self, X, labels):
        centroids = np.array([X[labels == i].mean(axis=0) if len(X[labels==i])>0 else X[np.random.randint(0, len(X))] for i in range(self.k)])
        return centroids

    def fit(self, X):
        self.centroids = self.initialize_centroids(X)

        for _ in range(self.max_iters):
            old_centroids = self.centroids.copy()
            labels = self.assign_clusters(X, self.centroids)
            self.centroids = self.update_centroids(X, labels)

            shift = np.linalg.norm(self.centroids - old_centroids)
            if shift < self.tol:
                break

        self.labels_ = labels
        return self

    def inertia(self, X):
        return sum(np.linalg.norm(X[i] - self.centroids[self.labels_[i]])**2 for i in range(len(X)))
