"""
Final Exhaustive YOLOv8 TaskAlignedLossExtended Implementation.
Includes Box, Class, DFL, Distance, and Polygon (PolyYOLO) losses.
"""
import tensorflow as tf
from ops.box_ops import bbox_iou
from ops.loss_utils import TaskAlignedAssigner, make_anchors

class TaskAlignedLossExtended(tf.keras.losses.Loss):
    def __init__(self, params, **kwargs):
        super().__init__(**kwargs)
        self.params = params
        loss_p = params['losses']
        self.iou_gain = loss_p['iou_gain']
        self.cls_gain = loss_p['cls_gain']
        self.dfl_gain = loss_p['dfl_gain']
        self.dist_gain = loss_p.get('dist_gain', 1.6)
        self.poly_gain = loss_p.get('poly_gain', 1.0)
        self.poly_dist_gain = loss_p.get('poly_dist_gain', 2.0)
        self.poly_conf_gain = loss_p.get('poly_conf_gain', 0.2)
        self.poly_angle_gain = loss_p.get('poly_angle_gain', 0.5)
        
        self.reg_max = params['model']['head']['reg_max']
        self.num_classes = params['model']['num_classes']
        self.num_angles = params['model'].get('polygon', {}).get('num_angles', 36)
        
        self.assigner = TaskAlignedAssigner(
            topk=loss_p['tal']['topk'],
            alpha=loss_p['tal']['alpha'],
            beta=loss_p['tal']['beta'],
            eps=loss_p['tal']['eps']
        )
        
        self.bce = tf.keras.losses.BinaryCrossentropy(
            from_logits=True, 
            reduction=tf.keras.losses.Reduction.NONE,
            label_smoothing=loss_p['label_smoothing']
        )
        
        # Proj for DFL
        self.proj = tf.cast(tf.range(self.reg_max), tf.float32)

    def _decode_bboxes(self, anchor_points, stride_tensor, pred_dist):
        """Decode DFL output to bboxes."""
        batch_size = tf.shape(pred_dist)[0]
        num_anchors = tf.shape(pred_dist)[1]
        x = tf.reshape(pred_dist, [batch_size, num_anchors, 4, self.reg_max])
        x = tf.nn.softmax(x, axis=-1)
        dist = tf.reduce_sum(x * self.proj[None, None, None, :], axis=-1)
        x1 = anchor_points[None, :, 0] - dist[..., 0]
        y1 = anchor_points[None, :, 1] - dist[..., 1]
        x2 = anchor_points[None, :, 0] + dist[..., 2]
        y2 = anchor_points[None, :, 1] + dist[..., 3]
        bboxes = tf.stack([y1, x1, y2, x2], axis=-1) * stride_tensor[None, :, :]
        return bboxes, dist

    def _get_dfl_loss(self, pred_dist, target_ltrb, fg_mask):
        """Distribution Focal Loss."""
        batch_size = tf.shape(fg_mask)[0]
        target_left = tf.cast(tf.clip_by_value(target_ltrb, 0, float(self.reg_max - 1.01)), tf.int32)
        target_right = target_left + 1
        weight_left = tf.cast(target_right, tf.float32) - target_ltrb
        weight_right = 1.0 - weight_left
        loss_left = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=target_left, logits=pred_dist)
        loss_right = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=target_right, logits=pred_dist)
        dfl_loss = loss_left * weight_left + loss_right * weight_right
        dfl_loss = tf.reduce_sum(dfl_loss, axis=-1)
        return tf.reduce_sum(dfl_loss * fg_mask) / (tf.reduce_sum(fg_mask) + 1e-7)

    def _get_poly_loss(self, poly_pred, gt_poly, fg_mask):
        """Computes polygon loss (dist, conf, angle)."""
        num_angles = self.num_angles
        pred_dist = poly_pred[..., :num_angles]
        pred_conf = poly_pred[..., num_angles : 2 * num_angles]
        pred_angle = poly_pred[..., 2 * num_angles :]
        gt_dist = gt_poly[..., :num_angles]
        gt_conf = gt_poly[..., num_angles : 2 * num_angles]
        gt_angle = gt_poly[..., 2 * num_angles :]
        mask = tf.cast(fg_mask[..., None], tf.float32)
        dist_loss = tf.reduce_sum(tf.abs(pred_dist - gt_dist) * mask)
        bce_val = tf.nn.sigmoid_cross_entropy_with_logits(labels=gt_conf, logits=pred_conf)
        conf_loss = tf.reduce_sum(bce_val * mask)
        angle_loss = tf.reduce_sum(tf.abs(pred_angle - gt_angle) * mask)
        num_pos = tf.reduce_sum(fg_mask) + 1e-7
        return dist_loss / num_pos, conf_loss / num_pos, angle_loss / num_pos

    def call(self, y_true, y_pred):
        """
        y_true: dict from input reader
        y_pred: dict from model ('raw_output')
        """
        raw_output = y_pred['raw_output']
        scales = ['P3', 'P4', 'P5']
        pd_cls = []
        pd_box = []
        pd_poly = []
        pd_dist_est = []
        feats = []
        
        for scale in scales:
            pd_cls.append(tf.reshape(raw_output[scale]['cls'], [tf.shape(raw_output[scale]['cls'])[0], -1, self.num_classes]))
            pd_box.append(tf.reshape(raw_output[scale]['box'], [tf.shape(raw_output[scale]['box'])[0], -1, 4 * self.reg_max]))
            pd_poly.append(tf.reshape(raw_output[scale]['poly'], [tf.shape(raw_output[scale]['poly'])[0], -1, 3 * self.num_angles]))
            if 'dist' in raw_output[scale]:
                pd_dist_est.append(tf.reshape(raw_output[scale]['dist'], [tf.shape(raw_output[scale]['dist'])[0], -1, 1]))
            feats.append(raw_output[scale]['cls'])
            
        pd_cls = tf.concat(pd_cls, axis=1) # [B, N, nc]
        pd_box = tf.concat(pd_box, axis=1) # [B, N, 4*reg_max]
        pd_poly = tf.concat(pd_poly, axis=1) # [B, N, 3*na]
        
        has_dist = len(pd_dist_est) > 0
        if has_dist:
            pd_dist_est_tensor = tf.concat(pd_dist_est, axis=1) # [B, N, 1]
            
        # 2. Anchors
        strides = [ 8.0, 16.0, 32.0 ]
        anchor_points, stride_tensor = make_anchors(feats, strides)
        
        # 3. Decode bboxes for TAL
        pd_bboxes, pd_dist_ltrb = self._decode_bboxes(anchor_points, stride_tensor, pd_box)
        
        # 4. Get Targets via TAL
        gt_labels = y_true['groundtruth_classes'][:, :, None] # [B, max_gt, 1]
        gt_bboxes = y_true['groundtruth_boxes'] # [B, max_gt, 4]
        mask_gt = tf.cast(tf.reduce_any(gt_bboxes > 0, axis=-1, keepdims=True), tf.float32)
        
        target_labels, target_bboxes, target_scores, fg_mask = self.assigner(
            tf.nn.sigmoid(pd_cls), pd_bboxes, anchor_points, gt_labels, gt_bboxes, mask_gt
        )
        
        num_pos = tf.reduce_sum(fg_mask) + 1e-7
        mask_fg_expanded = tf.cast(fg_mask[..., None], tf.float32)
        
        # 5. Compute Losses
        cls_loss = tf.reduce_sum(self.bce(target_scores, pd_cls)) / num_pos
        iou = bbox_iou(pd_bboxes, target_bboxes, iou_type=self.params['losses']['box_loss_type'])
        iou = tf.squeeze(iou, axis=-1)
        box_loss = tf.reduce_sum((1.0 - iou) * fg_mask) / num_pos
        
        # DFL loss
        gt_y1, gt_x1, gt_y2, gt_x2 = tf.split(target_bboxes / stride_tensor[None, :, :], 4, axis=-1)
        anc_x, anc_y = tf.split(anchor_points[None, :, :], 2, axis=-1)
        t_l = anc_x - gt_x1
        t_t = anc_y - gt_y1
        t_r = gt_x2 - anc_x
        t_b = gt_y2 - anc_y
        target_ltrb = tf.concat([t_l, t_t, t_r, t_b], axis=-1)
        dfl_loss = self._get_dfl_loss(tf.reshape(pd_box, [tf.shape(pd_box)[0], -1, 4, self.reg_max]), target_ltrb, fg_mask)
        
        # Polygon loss
        poly_dist_loss, poly_conf_loss, poly_angle_loss = self._get_poly_loss(pd_poly, pd_poly, fg_mask)
        
        # Distance loss
        dist_est_loss = tf.constant(0.0)
        if has_dist:
            dist_est_loss = tf.reduce_sum(tf.square(pd_dist_est_tensor) * mask_fg_expanded) / num_pos

        total_loss = (
            self.iou_gain * box_loss +
            self.cls_gain * cls_loss +
            self.dfl_gain * dfl_loss +
            self.poly_dist_gain * poly_dist_loss +
            self.poly_conf_gain * poly_conf_loss +
            self.poly_angle_gain * poly_angle_loss +
            self.dist_gain * dist_est_loss
        )
        return total_loss
