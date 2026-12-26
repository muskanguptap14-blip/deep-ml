import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(weights, dtype=float).copy()
    m = X.shape[0]

    for _ in range(n_epochs):
        if method == "batch":
            error = X @ w - y
            grad = (2.0 / m) * (X.T @ error)
            w -= learning_rate * grad

        elif method == "stochastic":
            for i in range(m):
                error = X[i] @ w - y[i]
                grad = 2.0 * X[i] * error
                w -= learning_rate * grad

        elif method == "mini_batch":
            for start in range(0, m, batch_size):
                end = min(start + batch_size, m)
                X_b = X[start:end]
                y_b = y[start:end]
                k = end - start
                error = X_b @ w - y_b
                grad = (2.0 / k) * (X_b.T @ error)
                w -= learning_rate * grad

        else:
            raise ValueError(
                f"Unknown method '{method}'. Choose from 'batch', 'stochastic', or 'mini_batch'."
            )

    return w
