"""
Serving signatures for YOLOv8.
"""
import tensorflow as tf
from ops.nms import non_max_suppression_with_attributes
from ops.loss_utils import make_anchors

class YOLOv8ServingModule(tf.Module):
    """
    Module for exporting YOLOv8 signatures.
    """
    def __init__(self, model, params):
        super().__init__()
        self.model = model
        self.params = params
        self.reg_max = params['model']['head']['reg_max']
        self.num_classes = params['model']['num_classes']
        self.num_angles = params['model'].get('polygon', {}).get('num_angles', 36)
        self.proj = tf.cast(tf.range(self.reg_max), tf.float32)

    def _decode_bboxes(self, anchor_points, stride_tensor, pred_dist):
        """Standard YOLOv8 bbox decoding."""
        batch_size = tf.shape(pred_dist)[0]
        num_anchors = tf.shape(pred_dist)[1]
        x = tf.reshape(pred_dist, [batch_size, num_anchors, 4, self.reg_max])
        x = tf.nn.softmax(x, axis=-1)
        dist = tf.reduce_sum(x * self.proj[None, None, None, :], axis=-1)
        
        x1 = anchor_points[None, :, 0] - dist[..., 0]
        y1 = anchor_points[None, :, 1] - dist[..., 1]
        x2 = anchor_points[None, :, 0] + dist[..., 2]
        y2 = anchor_points[None, :, 1] + dist[..., 3]
        
        return tf.stack([y1, x1, y2, x2], axis=-1) * stride_tensor[None, :, :]

    @tf.function
    def serve_detect(self, images):
        """Complete detection signature with post-processing."""
        raw_output = self.model(images, training=False)['raw_output']
        
        scales = ['P3', 'P4', 'P5']
        pd_cls = []
        pd_box = []
        pd_poly = []
        pd_dist = []
        feats = []
        
        for scale in scales:
            pd_cls.append(tf.reshape(raw_output[scale]['cls'], [tf.shape(images)[0], -1, self.num_classes]))
            pd_box.append(tf.reshape(raw_output[scale]['box'], [tf.shape(images)[0], -1, 4 * self.reg_max]))
            pd_poly.append(tf.reshape(raw_output[scale]['poly'], [tf.shape(images)[0], -1, 3 * self.num_angles]))
            if 'dist' in raw_output[scale]:
                pd_dist.append(tf.reshape(raw_output[scale]['dist'], [tf.shape(images)[0], -1, 1]))
            feats.append(raw_output[scale]['cls'])
            
        pd_cls = tf.concat(pd_cls, axis=1) # [B, N, nc]
        pd_box = tf.concat(pd_box, axis=1) # [B, N, 4*reg_max]
        pd_poly = tf.concat(pd_poly, axis=1) # [B, N, 3*na]
        
        # Anchors
        strides = [8.0, 16.0, 32.0]
        anchor_points, stride_tensor = make_anchors(feats, strides)
        
        # Decode
        bboxes = self._decode_bboxes(anchor_points, stride_tensor, pd_box)
        scores = tf.nn.sigmoid(pd_cls)
        
        # Max score and class
        final_scores = tf.reduce_max(scores, axis=-1)
        final_classes = tf.cast(tf.argmax(scores, axis=-1), tf.float32)
        
        # NMS
        attrs = {'polygons': pd_poly}
        if pd_dist:
            attrs['distance'] = tf.concat(pd_dist, axis=1)
            
        nms_results = non_max_suppression_with_attributes(
            bboxes, final_scores, final_classes, 
            attributes=attrs,
            max_output_size=self.params['postprocessing']['max_detections'],
            iou_threshold=self.params['postprocessing']['nms_iou_thresh'],
            score_threshold=self.params['postprocessing']['score_thresh']
        )
        
        return nms_results

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, None, None, 3], dtype=tf.uint8)])
    def detect(self, images):
        """Inference signature with NMS."""
        # Dynamic resizing to 640
        x = tf.image.resize(images, [640, 640])
        x = tf.cast(x, tf.float32) / 255.0
        return self.serve_detect(x)
