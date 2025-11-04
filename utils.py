import math


class ExpMovingAverage:
    """Exponential moving average filter for smoothing values"""
    
    def __init__(self, alpha=0.2):
        """
        Initialize exponential moving average.
        
        Args:
            alpha: smoothing factor [0;1], lower = more stable, higher = less stable
        """
        self.alpha = alpha
        self.old_value = None
        self.unset = True
    
    def clear(self):
        """Reset the filter to uninitialized state"""
        self.unset = True
        self.old_value = None
    
    def add(self, value):
        """
        Add a new value to the moving average
        
        Args:
            value: new value to add
        """
        if self.unset:
            self.old_value = value
            self.unset = False
        else:
            new_value = self.old_value + self.alpha * (value - self.old_value)
            self.old_value = new_value
    
    def get(self):
        """Get the current exponential moving average value"""
        return self.old_value if self.old_value is not None else 0.0


# Vector operations (using tuples or lists as 2D points)

def sub(b, a):
    """Subtract vector a from vector b"""
    return (b[0] - a[0], b[1] - a[1])


def mul_vectors(b, a):
    """Element-wise multiplication of two vectors"""
    return (b[0] * a[0], b[1] * a[1])


def add(b, a):
    """Add two vectors"""
    return (b[0] + a[0], b[1] + a[1])


def mul(v, t):
    """Multiply vector by scalar"""
    return (v[0] * t, v[1] * t)


def dot(a, b):
    """Compute dot product of two vectors"""
    return b[0] * a[0] + b[1] * a[1]


def dist(v):
    """Compute distance (magnitude) of a vector"""
    return math.sqrt(v[0] * v[0] + v[1] * v[1])


def point_on_segment(line0, line1, pt):
    """
    Find the closest point on a line segment to a given point
    
    Args:
        line0: start point of line segment (tuple or list)
        line1: end point of line segment (tuple or list)
        pt: point to project onto segment (tuple or list)
    
    Returns:
        tuple: closest point on the line segment
    """
    v = sub(pt, line0)
    direction = sub(line1, line0)
    length = dist(direction)
    inv = 1.0 / (length + 1e-6)
    direction = mul(direction, inv)
    
    t = dot(direction, v)
    
    if t >= length:
        return line1
    elif t <= 0:
        return line0
    
    return add(line0, mul(direction, t))


def dist2line(line0, line1, pt):
    """
    Calculate perpendicular distance from a point to a line segment
    
    Args:
        line0: start point of line segment (tuple or list)
        line1: end point of line segment (tuple or list)
        pt: point to measure distance from (tuple or list)
    
    Returns:
        float: perpendicular distance
    """
    closest_pt = point_on_segment(line0, line1, pt)
    return dist(sub(closest_pt, pt))