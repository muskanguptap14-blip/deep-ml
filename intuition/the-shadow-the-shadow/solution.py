import math
def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    ax, ay= arrow
    dx,dy =direction
    dot = ax * dx + ay *dy
    norm = math.hypot(dx,dy)
    if norm == 0:
        return 0.0
    return dot/ norm