"""
Task-Aligned Label Assignment (TAL) for YOLOv8.
"""
import tensorflow as tf
from ops.box_ops import bbox_iou

def make_anchors(feats, strides, grid_cell_offset=0.5):
    """Generate anchors from features."""
    anchor_points, stride_tensor = [], []
    assert feats is not None
    for i, stride in enumerate(strides):
        _, h, w, _ = feats[i].shape
        sx = tf.range(w, dtype=tf.float32) + grid_cell_offset
        sy = tf.range(h, dtype=tf.float32) + grid_cell_offset
        grid_x, grid_y = tf.meshgrid(sx, sy)
        anchor_points.append(tf.reshape(tf.stack([grid_x, grid_y], axis=-1), [-1, 2]))
        stride_tensor.append(tf.fill([h * w, 1], stride))
    return tf.concat(anchor_points, axis=0), tf.concat(stride_tensor, axis=0)

class TaskAlignedAssigner:
    """
    Assigns GT boxes to anchor points using alignment metric:
    align_metric = cls_score^alpha * iou^beta
    """
    def __init__(self, topk=10, alpha=0.5, beta=6.0, eps=1e-9):
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt):
        """
        Calculates positive mask for each GT.
        pd_scores: [B, n_anc, n_cls]
        pd_bboxes: [B, n_anc, 4]
        gt_labels: [B, n_gt, 1]
        gt_bboxes: [B, n_gt, 4]
        anc_points: [n_anc, 2]
        mask_gt: [B, n_gt, 1]
        """
        # 1. Compute Pairwise IoU: [B, n_anc, n_gt]
        pd_bboxes_exp = tf.expand_dims(pd_bboxes, 2) # [B, n_anc, 1, 4]
        gt_bboxes_exp = tf.expand_dims(gt_bboxes, 1) # [B, 1, n_gt, 4]
        overlaps = bbox_iou(pd_bboxes_exp, gt_bboxes_exp, iou_type='iou') # [B, n_anc, n_gt, 1]
        overlaps = tf.squeeze(overlaps, axis=-1) # [B, n_anc, n_gt]

        # 2. Compute Alignment Metric
        # Extract scores for the GT classes
        # pd_scores: [B, n_anc, n_cls]
        # gt_labels: [B, n_gt, 1]
        batch_size = tf.shape(pd_scores)[0]
        n_anc = tf.shape(pd_scores)[1]
        n_gt = tf.shape(gt_labels)[1]

        # Create indexing for scores
        b_idx = tf.range(batch_size)[:, None, None]
        b_idx = tf.tile(b_idx, [1, n_anc, n_gt])
        a_idx = tf.range(n_anc)[None, :, None]
        a_idx = tf.tile(a_idx, [batch_size, 1, n_gt])
        c_idx = tf.tile(tf.cast(gt_labels, tf.int32)[:, None, :, 0], [1, n_anc, 1])

        indices = tf.stack([b_idx, a_idx, c_idx], axis=-1)
        bbox_scores = tf.gather_nd(pd_scores, indices) # [B, n_anc, n_gt]
        
        # Alignment metric = score^alpha * iou^beta
        align_metric = tf.pow(bbox_scores, self.alpha) * tf.pow(overlaps, self.beta)

        # 3. Select top-k anchors per GT
        # align_metric: [B, n_anc, n_gt]
        # We need top-k along n_anc axis
        # Mask out invalid GTs
        metrics = align_metric * tf.cast(mask_gt[:, None, :, 0], tf.float32)
        topk_metrics, topk_indices = tf.nn.top_k(tf.transpose(metrics, [0, 2, 1]), k=self.topk)
        
        # Create topk mask
        topk_mask = tf.one_hot(topk_indices, n_anc) # [B, n_gt, k, n_anc]
        topk_mask = tf.reduce_sum(topk_mask, axis=2) # [B, n_gt, n_anc]
        topk_mask = tf.transpose(topk_mask, [0, 2, 1]) # [B, n_anc, n_gt]
        topk_mask = topk_mask * tf.cast(tf.transpose(topk_metrics[:, :, -1:], [0, 2, 1]) > 0, tf.float32) # ensure > 0

        # 4. Check if anchors are in GT boxes
        # anc_points: [n_anc, 2] (x, y)
        # gt_bboxes: [B, n_gt, 4] (y1, x1, y2, x2)
        gt_x1y1 = tf.gather(gt_bboxes, [1, 0], axis=-1)
        gt_x2y2 = tf.gather(gt_bboxes, [3, 2], axis=-1)
        lt = anc_points[None, :, None, :] - gt_x1y1[:, None, :, :] # [B, n_anc, n_gt, 2] (x-x1, y-y1)
        rb = gt_x2y2[:, None, :, :] - anc_points[None, :, None, :] # [B, n_anc, n_gt, 2] (x2-x, y2-y)
        is_in_gts = tf.reduce_all(tf.concat([lt, rb], axis=-1) > 0, axis=-1) # [B, n_anc, n_gt]
        
        # Final mask for each GT
        mask_pos = topk_mask * tf.cast(is_in_gts, tf.float32)
        return mask_pos, align_metric, overlaps

    def __call__(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        """
        Assigns GTs to anchors.
        """
        # pd_scores: [B, n_anc, n_cls] (sigmoid activated)
        # pd_bboxes: [B, n_anc, 4]
        # anc_points: [n_anc, 2]
        # gt_labels: [B, n_gt, 1]
        # gt_bboxes: [B, n_gt, 4]
        # mask_gt: [B, n_gt, 1] (binary mask for padded GTs)

        mask_pos, align_metric, overlaps = self.get_pos_mask(
            pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt
        )

        # Handle multi-GT assignment conflicts
        # Each anchor should be assigned to at most one GT
        # Pick the one with the highest alignment metric
        
        # align_metric: [B, n_anc, n_gt]
        # mask_pos: [B, n_anc, n_gt]
        
        # Find which GT has max alignment for each anchor
        masked_metrics = align_metric * mask_pos
        is_max_metric = tf.equal(masked_metrics, tf.reduce_max(masked_metrics, axis=-1, keepdims=True))
        is_max_metric = tf.cast(is_max_metric, tf.float32) * tf.cast(tf.reduce_max(masked_metrics, axis=-1, keepdims=True) > 0, tf.float32)
        
        # Ensure only one GT is selected per anchor if multiple have same max metric (unlikely but possible)
        # Use cumsum trick to pick first one
        can_assign = tf.cast(tf.cumsum(is_max_metric, axis=-1) == 1, tf.float32)
        mask_pos = mask_pos * is_max_metric * can_assign # [B, n_anc, n_gt]
        
        # fg_mask: which anchors are foreground
        fg_mask = tf.reduce_sum(mask_pos, axis=-1) # [B, n_anc]

        # target_labels
        target_labels = tf.reduce_sum(mask_pos * tf.cast(gt_labels[:, None, :, 0], tf.float32), axis=-1)
        target_labels = tf.cast(target_labels, tf.int64)

        # target_bboxes
        target_bboxes = tf.reduce_sum(mask_pos[:, :, :, None] * gt_bboxes[:, None, :, :], axis=2)

        # target_scores
        # Ultralytics uses alignment metric as target score for classification
        # and multiplies it by IoU
        # target_scores = mask_pos * align_metric / (max_metric_per_gt + eps)
        # For simplicity and standard TAL:
        n_cls = tf.shape(pd_scores)[-1]
        target_scores = tf.one_hot(target_labels, n_cls)
        target_scores = target_scores * fg_mask[:, :, None]
        
        # Normalize target scores by IoU as in YOLOv8
        # We need the IoU of the assigned GT for each anchor
        assigned_iou = tf.reduce_sum(mask_pos * overlaps, axis=-1)
        target_scores = target_scores * assigned_iou[:, :, None]

        return target_labels, target_bboxes, target_scores, fg_mask
