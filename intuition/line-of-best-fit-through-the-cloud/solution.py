def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    numerator= sum(x*y for x,y in zip(xs, ys))
    denominator= sum(x*x for x in xs)
    return numerator / denominator
