
def orthogonal_projection(v, L):
    """
    Compute the orthogonal projection of vector v onto line L.

    :param v: The vector to be projected
    :param L: The line vector defining the direction of projection
    :return: List representing the projection of v onto """
    v_dot_L = sum(a*b for a,b in zip(v, L))
    L_dot_L = sum(b*b for b in L)
    scalar =v_dot_L /L_dot_L
    return[round(scalar *b, 3) for b in L]