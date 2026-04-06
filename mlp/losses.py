import numpy as np

class MSELoss:
    def __init__(self):
        self.pred = None
        self.target = None

    def forward(self, pred, target):
        self.pred = pred
        self.target = target
        return np.mean((pred - target) ** 2)

    def backward(self):
        N = self.pred.shape[0]
        return 2.0 * (self.pred - self.target) / N