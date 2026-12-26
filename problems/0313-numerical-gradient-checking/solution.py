import numpy as np

def numerical_gradient_check(f, x, analytical_grad, epsilon=1e-7):
    """
    Perform numerical gradient checking using centered finite differences.
    
    Args:
        f: A function that takes a numpy array and returns a scalar
        x: numpy array, the point at which to check gradient
        analytical_grad: numpy array, the analytically computed gradient
        epsilon: float, small value for finite difference approximation
    
    Returns:
        tuple: (numerical_grad, relative_error)
    """
    # Your code here
    x = np.asarray(x, dtype=float)
    analytical_grad = np.asarray(analytical_grad, dtype=float)

    if analytical_grad.shape != x.shape:
        raise ValueError(
            f"analytical_grad shape {analytical_grad.shape} does not match x shape {x.shape}."
        )

    numerical_grad = np.zeros_like(x, dtype=float)

    # Iterate over every coordinate regardless of ndim (0D, 1D, 2D, ND).
    for idx in np.ndindex(*x.shape):
        x_plus = x.copy()
        x_minus = x.copy()

        x_plus[idx] += epsilon
        x_minus[idx] -= epsilon

        f_plus = float(f(x_plus))
        f_minus = float(f(x_minus))

        numerical_grad[idx] = (f_plus - f_minus) / (2.0 * epsilon)

    diff_norm = np.linalg.norm(numerical_grad - analytical_grad)
    sum_norm = np.linalg.norm(numerical_grad) + np.linalg.norm(analytical_grad)

    if sum_norm == 0.0:
        relative_error = 0.0
    else:
        relative_error = float(diff_norm / sum_norm)

    return numerical_grad, relative_error
