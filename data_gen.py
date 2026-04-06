import numpy as np

def generate_data(num_samples=10000):
    X = np.random.randn(num_samples, 4)
    Y = np.zeros((num_samples, 4))
    
    Y[:, 0] = X[:, 0] ** 2
    Y[:, 1] = 3 * X[:, 1]
    Y[:, 2] = 5 * X[:, 3] - X[:, 2]
    Y[:, 3] = 3
    
    return X, Y

if __name__ == "__main__":
    X, Y = generate_data()
    np.save("X_data.npy", X)
    np.save("Y_data.npy", Y)