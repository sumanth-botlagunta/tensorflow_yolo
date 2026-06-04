"""
Comprehensive YOLOv8 Augmentations in Pure TensorFlow.
Optimized for H100 GPU clusters via tf.function.
"""
import tensorflow as tf
import numpy as np

def random_hsv(image, h_gain=0.015, s_gain=0.7, v_gain=0.4):
    """Random HSV color jitter."""
    r = tf.random.uniform([3], minval=-1.0, maxval=1.0)
    hue = r[0] * h_gain
    sat = r[1] * s_gain + 1.0
    val = r[2] * v_gain + 1.0
    
    # Convert RGB to HSV
    image_hsv = tf.image.rgb_to_hsv(image / 255.0)
    
    # Apply gains
    h, s, v = tf.split(image_hsv, 3, axis=-1)
    h = tf.math.mod(h + hue, 1.0)
    s = tf.clip_by_value(s * sat, 0.0, 1.0)
    v = tf.clip_by_value(v * val, 0.0, 1.0)
    
    image_hsv = tf.concat([h, s, v], axis=-1)
    return tf.image.hsv_to_rgb(image_hsv) * 255.0

def bgr_swap(image, prob=0.5):
    """Randomly swaps RGB to BGR."""
    if tf.random.uniform([]) < prob:
        return image[..., ::-1]
    return image

def random_flip(image, boxes, px=0.5, py=0.0):
    """Random horizontal and vertical flip."""
    # Horizontal flip
    if tf.random.uniform([]) < px:
        image = tf.image.flip_left_right(image)
        y1, x1, y2, x2 = tf.split(boxes, 4, axis=-1)
        boxes = tf.concat([y1, 1.0 - x2, y2, 1.0 - x1], axis=-1)
        
    # Vertical flip
    if tf.random.uniform([]) < py:
        image = tf.image.flip_up_down(image)
        y1, x1, y2, x2 = tf.split(boxes, 4, axis=-1)
        boxes = tf.concat([1.0 - y2, x1, 1.0 - y1, x2], axis=-1)
        
    return image, boxes

def get_random_affine_matrix(img_size, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0):
    """Generates a random affine matrix."""
    angle = tf.random.uniform([], -degrees, degrees) * (np.pi / 180.0)
    s = tf.random.uniform([], 1.0 - scale, 1.0 + scale)
    tx = tf.random.uniform([], -translate, translate) * img_size
    ty = tf.random.uniform([], -translate, translate) * img_size
    
    # Rotation + Scale
    # [s*cos(a), -s*sin(a), tx]
    # [s*sin(a),  s*cos(a), ty]
    # [0,         0,        1 ]
    cos_a = tf.cos(angle)
    sin_a = tf.sin(angle)
    
    # Matrix construction
    # We return 8 parameters for tf.raw_ops.ImageProjectiveTransformV2:
    # [a0, a1, a2, b0, b1, b2, c0, c1]
    # where x' = (a0x + a1y + a2) / (c0x + c1y + 1)
    # y' = (b0x + b1y + b2) / (c0x + c1y + 1)
    
    # Inverse matrix for forward mapping
    m0 = s * cos_a
    m1 = -s * sin_a
    m2 = tx
    m3 = s * sin_a
    m4 = s * cos_a
    m5 = ty
    
    return tf.convert_to_tensor([m0, m1, m2, m3, m4, m5, 0.0, 0.0], dtype=tf.float32)

def apply_affine(image, boxes, matrix, img_size):
    """Applies affine transform to image and boxes."""
    # 1. Transform image
    image = tf.raw_ops.ImageProjectiveTransformV2(
        images=image[None, ...],
        transforms=matrix[None, ...],
        output_shape=[img_size, img_size],
        interpolation="BILINEAR"
    )[0]
    
    # 2. Transform boxes
    # boxes: [N, 4] (y1, x1, y2, x2) normalized
    n = tf.shape(boxes)[0]
    if n == 0:
        return image, boxes
        
    # Unnormalize
    b = boxes * float(img_size)
    y1, x1, y2, x2 = tf.split(b, 4, axis=-1)
    
    # Create 4 corners
    # (x1, y1), (x2, y1), (x1, y2), (x2, y2)
    corners = tf.stack([
        tf.concat([x1, y1], axis=-1),
        tf.concat([x2, y1], axis=-1),
        tf.concat([x1, y2], axis=-1),
        tf.concat([x2, y2], axis=-1)
    ], axis=1) # [N, 4, 2]
    
    # Pad with 1s for matrix multiplication
    corners_homo = tf.concat([corners, tf.ones([n, 4, 1])], axis=-1) # [N, 4, 3]
    
    # Affine matrix [a0, a1, a2, b0, b1, b2, c0, c1] 
    # -> [[a0, a1, a2], [b0, b1, b2], [0, 0, 1]]
    m = tf.reshape(tf.concat([matrix[:6], tf.constant([0.0, 0.0, 1.0])], axis=0), [3, 3])
    
    # Transform corners
    new_corners_homo = tf.matmul(corners_homo, tf.transpose(m)) # [N, 4, 3]
    new_corners = new_corners_homo[..., :2] / new_corners_homo[..., 2:3]
    
    # New min/max
    nx1 = tf.reduce_min(new_corners[..., 0], axis=1)
    ny1 = tf.reduce_min(new_corners[..., 1], axis=1)
    nx2 = tf.reduce_max(new_corners[..., 0], axis=1)
    ny2 = tf.reduce_max(new_corners[..., 1], axis=1)
    
    new_bboxes = tf.stack([ny1, nx1, ny2, nx2], axis=-1)
    
    # Clip and normalize
    new_bboxes = tf.clip_by_value(new_bboxes, 0.0, float(img_size)) / float(img_size)
    
    # Filter boxes with zero area
    area = (new_bboxes[:, 2] - new_bboxes[:, 0]) * (new_bboxes[:, 3] - new_bboxes[:, 1])
    mask = area > 1e-4
    
    return image, tf.boolean_mask(new_bboxes, mask)

def cutmix(image1, boxes1, labels1, image2, boxes2, labels2, img_size):
    """CutMix augmentation."""
    r = tf.random.uniform([])
    W, H = img_size, img_size
    cut_rat = tf.sqrt(1. - r)
    cut_w = tf.cast(float(W) * cut_rat, tf.int32)
    cut_h = tf.cast(float(H) * cut_rat, tf.int32)
    cx = tf.random.uniform([], 0, W, dtype=tf.int32)
    cy = tf.random.uniform([], 0, H, dtype=tf.int32)
    bbx1 = tf.clip_by_value(cx - cut_w // 2, 0, W)
    bby1 = tf.clip_by_value(cy - cut_h // 2, 0, H)
    bbx2 = tf.clip_by_value(cx + cut_w // 2, 0, W)
    bby2 = tf.clip_by_value(cy + cut_h // 2, 0, H)

    # 1. Image Masking
    mask = tf.zeros([H, W, 1], dtype=tf.float32)
    indices = tf.stack(tf.meshgrid(tf.range(bby1, bby2), tf.range(bbx1, bbx2), indexing='ij'), axis=-1)
    mask = tf.tensor_scatter_nd_update(mask, indices, tf.ones([bby2-bby1, bbx2-bbx1, 1], dtype=tf.float32))
    image = image1 * (1. - mask) + image2 * mask
    
    # 2. Box Selection
    b2 = boxes2 * float(img_size)
    b2_mask = (b2[:, 1] >= float(bbx1)) & (b2[:, 3] <= float(bbx2)) & \
              (b2[:, 0] >= float(bby1)) & (b2[:, 2] <= float(bby2))
    boxes2_selected = tf.boolean_mask(boxes2, b2_mask)
    labels2_selected = tf.boolean_mask(labels2, b2_mask)
    
    b1 = boxes1 * float(img_size)
    b1_mask = ~((b1[:, 1] >= float(bbx1)) & (b1[:, 3] <= float(bbx2)) & \
                (b1[:, 0] >= float(bby1)) & (b1[:, 2] <= float(bby2)))
    boxes1_selected = tf.boolean_mask(boxes1, b1_mask)
    labels1_selected = tf.boolean_mask(labels1, b1_mask)
    
    boxes = tf.concat([boxes1_selected, boxes2_selected], axis=0)
    labels = tf.concat([labels1_selected, labels2_selected], axis=0)
    return image, boxes, labels

def mixup(image1, boxes1, labels1, image2, boxes2, labels2):
    """MixUp augmentation."""
    r = tf.random.uniform([], 0.4, 0.6)
    image = image1 * r + image2 * (1.0 - r)
    boxes = tf.concat([boxes1, boxes2], axis=0)
    labels = tf.concat([labels1, labels2], axis=0)
    return image, boxes, labels
