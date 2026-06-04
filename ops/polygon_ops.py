"""
Polygon operations for Polar-to-Cartesian conversion and metrics.
Following Poly-YOLOv8 research.
"""
import tensorflow as tf
import numpy as np

def polar_to_cartesian(center, radii, angles):
    """
    Converts polar coordinates to cartesian.
    center: [..., 2] (xc, yc)
    radii: [..., N]
    angles: [..., N]
    Returns: [..., N, 2] (x, y)
    """
    xc, yc = tf.split(center, 2, axis=-1)
    
    # x = xc + r * cos(theta)
    # y = yc + r * sin(theta)
    x = xc + radii * tf.cos(angles)
    y = yc + radii * tf.sin(angles)
    
    return tf.stack([x, y], axis=-1)

def get_uniform_angles(num_angles):
    """Generates uniform angles [0, 2pi)."""
    return tf.linspace(0.0, 2.0 * np.pi, num_angles + 1)[:-1]

def decode_polygons(center, poly_pred, num_angles=36):
    """
    Decodes polygon branch output.
    poly_pred: [..., num_angles * 3] (dist, conf, angle_offset)
    """
    dist = poly_pred[..., :num_angles]
    conf = tf.nn.sigmoid(poly_pred[..., num_angles : 2 * num_angles])
    angle_offset = poly_pred[..., 2 * num_angles :]
    
    base_angles = get_uniform_angles(num_angles)
    # Broadcast base_angles to match poly_pred shape
    angles = base_angles + angle_offset
    
    vertices = polar_to_cartesian(center, dist, angles)
    return vertices, conf
