import numpy as np

def matrixmul(a: list[list[int | float]], b: list[list[int | float]]) -> list[list[int | float]]:
    if not a or not b:
        return -1
    cols_a = len(a[0])
    rows_b = len(b)
    if any(len(row) != cols_a for row in a) or cols_a != rows_b:
        return -1
    cols_b = len(b[0])
    if any(len(row) != cols_b for row in b):
        return -1
    return (np.asarray(a) @ np.asarray(b)).tolist()