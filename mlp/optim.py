import numpy as np

class SGD:
    def __init__(self, parameters, lr=0.01, weight_decay=0.0, clip_value=None):
        self.parameters = parameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.clip_value = clip_value

    def step(self):
        for layer in self.parameters:
            if hasattr(layer, 'W'):
                dW = layer.dW
                db = layer.db

                if self.weight_decay > 0:
                    dW += self.weight_decay * layer.W

                if self.clip_value is not None:
                    dW = np.clip(dW, -self.clip_value, self.clip_value)
                    db = np.clip(db, -self.clip_value, self.clip_value)

                layer.W -= self.lr * dW
                layer.b -= self.lr * db