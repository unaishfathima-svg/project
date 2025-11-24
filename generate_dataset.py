
import numpy as np

def generate_dataset(n=500):
    np.random.seed(42)
    mean1 = [2, 2]
    mean2 = [7, 7]
    mean3 = [12, 2]

    cov = [[1, 0.5], [0.5, 1]]

    c1 = np.random.multivariate_normal(mean1, cov, n//3)
    c2 = np.random.multivariate_normal(mean2, cov, n//3)
    c3 = np.random.multivariate_normal(mean3, cov, n//3)

    data = np.vstack((c1, c2, c3))
    np.random.shuffle(data)
    return data
