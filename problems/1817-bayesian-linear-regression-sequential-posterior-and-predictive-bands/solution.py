import numpy as np


def posterior(X, y, m0, S0, sigma2):
    """
    Compute Gaussian posterior (mN, SN) for Bayesian linear regression.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    m0 = np.asarray(m0, dtype=float).reshape(-1)
    S0 = np.asarray(S0, dtype=float)

    S0_inv = np.linalg.inv(S0)
    precision_N = S0_inv + (X.T @ X) / sigma2
    SN = np.linalg.inv(precision_N)
    rhs = S0_inv @ m0 + (X.T @ y) / sigma2
    mN = SN @ rhs
    return mN, SN


def sequential_posterior(X, y, m0, S0, sigma2):
    """
    Process rows of X, y sequentially, using each posterior as the next prior.
    Returns (mN, SN, means) where means has shape (N, D).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    m = np.asarray(m0, dtype=float).reshape(-1).copy()
    S = np.asarray(S0, dtype=float).copy()

    N, D = X.shape
    means = np.zeros((N, D), dtype=float)

    for i in range(N):
        x_i = X[i : i + 1]
        y_i = y[i : i + 1]
        m, S = posterior(x_i, y_i, m, S, sigma2)
        means[i] = m

    return m, S, means


def predictive(X_test, mN, SN, sigma2):
    """
    Compute posterior predictive (mean, var) for each row in X_test.
    """
    X_test = np.asarray(X_test, dtype=float)
    mN = np.asarray(mN, dtype=float).reshape(-1)
    SN = np.asarray(SN, dtype=float)

    mean = X_test @ mN
    var = sigma2 + np.einsum("ni,ij,nj->n", X_test, SN, X_test)
    return mean, var
