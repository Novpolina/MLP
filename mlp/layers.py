import numpy as np

class Linear:
    def __init__(self, in_features, out_features):
        self.W = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
        self.b = np.zeros(out_features)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        self.x = x
        return np.dot(x, self.W) + self.b

    def backward(self, d_out):
        dW = np.dot(self.x.T, d_out)
        db = np.sum(d_out, axis=0)
        d_x = np.dot(d_out, self.W.T)
        self.dW += dW
        self.db += db
        return d_x

    def zero_grad(self):
        self.dW.fill(0)
        self.db.fill(0)

class ReLU:
    def __init__(self):
        self.x = None

    def forward(self, x):
        self.x = x
        return np.maximum(0, x)

    def backward(self, d_out):
        return d_out * (self.x > 0)