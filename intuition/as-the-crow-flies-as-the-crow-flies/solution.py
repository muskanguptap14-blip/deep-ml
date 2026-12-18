def distance(a, b):
  # a, b: points as lists of equal length (2D, 3D, or N-D)
  # return how far apart they are in a straight line
    return sum((y - x) ** 2 for x, y in zip(a, b)) ** 0.5
    pass
