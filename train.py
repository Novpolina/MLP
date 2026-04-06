import numpy as np
from mlp import MLP, Linear, ReLU, MSELoss, SGD

def load_data():
    X = np.load("X_data.npy")
    Y = np.load("Y_data.npy")
    return X, Y

def get_batches(X, Y, batch_size):
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    for i in range(0, X.shape[0], batch_size):
        batch_indices = indices[i:i+batch_size]
        yield X[batch_indices], Y[batch_indices]

def main():
    X, Y = load_data()

    model = MLP([
        Linear(4, 32),
        ReLU(),
        Linear(32, 16),
        ReLU(),
        Linear(16, 4)
    ])

    criterion = MSELoss()
    optimizer = SGD(model.layers, lr=0.001, weight_decay=1e-4, clip_value=1.0)

    num_epochs = 100
    batch_size = 32
    accumulation_steps = 4 

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        model.zero_grad()

        for step, (x_batch, y_batch) in enumerate(get_batches(X, Y, batch_size)):
            y_pred = model.forward(x_batch)
            
            loss = criterion.forward(y_pred, y_batch)
            epoch_loss += loss * x_batch.shape[0]
            
            d_out = criterion.backward()
            model.backward(d_out)
            
            if (step + 1) % accumulation_steps == 0:
                optimizer.step()
                model.zero_grad()

        epoch_loss /= X.shape[0]
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")
        
    print("\n--- Проверка результатов ---")
    for i in range(5):
        idx = np.random.randint(0, X.shape[0])
        x_sample = X[idx:idx+1]
        y_true = Y[idx:idx+1]
        y_pred = model.forward(x_sample)
        
        print(f"Пример {i+1}:")
        print(f"Входные данные x:    {np.round(x_sample[0], 3)}")
        print(f"Ожидаемый результат: {np.round(y_true[0], 3)}")
        print(f"Предсказание сети:   {np.round(y_pred[0], 3)}")
        print("-" * 30)

if __name__ == "__main__":
    main()