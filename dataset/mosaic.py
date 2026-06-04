"""
Mosaic Augmentation (4-image) in Pure TensorFlow.
"""
import tensorflow as tf

def mosaic4(images, boxes, classes, img_size):
    """
    Combines 4 images into one mosaic.
    images: [4, H, W, 3]
    boxes: [4, N, 4] (y1, x1, y2, x2 normalized [0, 1])
    classes: [4, N]
    """
    # Mosaic center
    yc = tf.cast(tf.random.uniform([], 0.5 * img_size, 1.5 * img_size), tf.int32)
    xc = tf.cast(tf.random.uniform([], 0.5 * img_size, 1.5 * img_size), tf.int32)
    
    mosaic_img = tf.zeros([img_size * 2, img_size * 2, 3], dtype=tf.float32)
    
    # Target image size for each component
    s = img_size
    
    # 1. Image Slicing and Placement
    # Top-Left (Quadrant 0)
    img0 = images[0]
    mosaic_img = tf.tensor_scatter_nd_update(
        mosaic_img, 
        tf.stack(tf.meshgrid(tf.range(yc), tf.range(xc), indexing='ij'), axis=-1),
        img0[s - yc:s, s - xc:s, :]
    )
    
    # Top-Right (Quadrant 1)
    img1 = images[1]
    mosaic_img = tf.tensor_scatter_nd_update(
        mosaic_img,
        tf.stack(tf.meshgrid(tf.range(yc), tf.range(xc, 2*s), indexing='ij'), axis=-1),
        img1[s - yc:s, 0:xc, :]
    )
    
    # Bottom-Left (Quadrant 2)
    img2 = images[2]
    mosaic_img = tf.tensor_scatter_nd_update(
        mosaic_img,
        tf.stack(tf.meshgrid(tf.range(yc, 2*s), tf.range(xc), indexing='ij'), axis=-1),
        img2[0:2*s - yc, s - xc:s, :]
    )
    
    # Bottom-Right (Quadrant 3)
    img3 = images[3]
    mosaic_img = tf.tensor_scatter_nd_update(
        mosaic_img,
        tf.stack(tf.meshgrid(tf.range(yc, 2*s), tf.range(xc, 2*s), indexing='ij'), axis=-1),
        img3[0:2*s - yc, 0:xc, :]
    )

    # 2. Box Adjustment
    new_boxes = []
    new_classes = []
    
    # Offset and clip boxes for each quadrant
    # Quad 0: offset (yc-s, xc-s)
    b0 = boxes[0] * s
    b0 = b0 + tf.constant([yc - s, xc - s, yc - s, xc - s], dtype=tf.float32)
    
    # Quad 1: offset (yc-s, xc)
    b1 = boxes[1] * s
    b1 = b1 + tf.constant([yc - s, xc, yc - s, xc], dtype=tf.float32)
    
    # Quad 2: offset (yc, xc-s)
    b2 = boxes[2] * s
    b2 = b2 + tf.constant([yc, xc - s, yc, xc - s], dtype=tf.float32)
    
    # Quad 3: offset (yc, xc)
    b3 = boxes[3] * s
    b3 = b3 + tf.constant([yc, xc, yc, xc], dtype=tf.float32)
    
    all_boxes = tf.concat([b0, b1, b2, b3], axis=0)
    all_classes = tf.concat([classes[0], classes[1], classes[2], classes[3]], axis=0)
    
    # Clip to mosaic boundaries [0, 2*s]
    all_boxes = tf.clip_by_value(all_boxes, 0.0, float(2 * s))
    
    # Filter out boxes with zero area
    area = (all_boxes[:, 2] - all_boxes[:, 0]) * (all_boxes[:, 3] - all_boxes[:, 1])
    mask = area > 1.0 # 1 pixel area threshold
    
    final_boxes = tf.boolean_mask(all_boxes, mask) / float(2 * s)
    final_classes = tf.boolean_mask(all_classes, mask)
    
    # Resize mosaic back to img_size
    mosaic_img = tf.image.resize(mosaic_img, [s, s])
    
    return mosaic_img, final_boxes, final_classes

@tf.function
def mosaic_batch(batch, params):
    """
    Applies mosaic to a batch of 4.
    """
    img_size = params['model']['input_size'][0]
    # For a full batch implementation, we'd need to loop over batch/4
    # and re-stack. This is complex for a general batch size.
    # Production YOLOv8 usually does this in the data loader before batching.
    return batch
