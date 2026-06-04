"""
Convert dataset to sharded TFRecord files.
Usage: python scripts/convert_to_tfrecord.py \
    --input_dir /data/raw \
    --output_dir /data/tfrecords \
    --num_shards 256 \
    --num_workers 26
"""
import os
import glob
import multiprocessing
import json
import argparse
from tqdm import tqdm
import tensorflow as tf
import cv2
import numpy as np

def _bytes_feature(value):
    """Returns a bytes_list from a string / byte."""
    if isinstance(value, type(tf.constant(0))):
        value = value.numpy()
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _float_feature(value):
    """Returns a float_list from a float / double."""
    if not isinstance(value, (list, np.ndarray)):
        value = [value]
    return tf.train.Feature(float_list=tf.train.FloatList(value=value))

def _int64_feature(value):
    """Returns an int64_list from a bool / enum / int / uint."""
    if not isinstance(value, (list, np.ndarray)):
        value = [value]
    return tf.train.Feature(int64_list=tf.train.Int64List(value=value))

def create_tf_example(image_path, annotations, max_vertices=70):
    """
    Creates a tf.train.Example matching the contract in Section 6.4.
    """
    with tf.io.gfile.GFile(image_path, 'rb') as f:
        image_bytes = f.read()
        
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    
    # annotations is a list of dicts: {'bbox': [y1, x1, y2, x2], 'cls': label, 'poly': [...]}
    # bboxes should be normalized [0, 1]
    bboxes = []
    classes = []
    areas = []
    is_crowd = []
    polygons = []
    dists = []
    
    for ann in annotations:
        bboxes.extend(ann['bbox']) # y1x1y2x2
        classes.append(ann['cls'])
        areas.append(ann.get('area', (ann['bbox'][2]-ann['bbox'][0])*(ann['bbox'][3]-ann['bbox'][1])*h*w))
        is_crowd.append(int(ann.get('is_crowd', 0)))
        
        # Polygon padding
        poly = ann.get('poly', [])
        if len(poly) < max_vertices * 2:
            poly = poly + [-1.0] * (max_vertices * 2 - len(poly))
        polygons.extend(poly[:max_vertices*2])
        
        dists.append(ann.get('dist', 0.0))

    feature = {
        'source_id': _bytes_feature(os.path.basename(image_path).encode('utf-8')),
        'image': _bytes_feature(image_bytes),
        'height': _int64_feature(h),
        'width': _int64_feature(w),
        'groundtruth_classes': _int64_feature(classes),
        'groundtruth_boxes': _float_feature(bboxes),
        'groundtruth_is_crowd': _int64_feature(is_crowd),
        'groundtruth_area': _float_feature(areas),
        'groundtruth_polygons': _float_feature(polygons),
        'groundtruth_dists': _float_feature(dists),
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))

def process_shard(args):
    shard_id, items, output_dir, num_shards = args
    shard_filename = f'shard-{shard_id:05d}-of-{num_shards:05d}.tfrecord'
    shard_path = os.path.join(output_dir, shard_filename)
    
    written_count = 0
    with tf.io.TFRecordWriter(shard_path) as writer:
        for item in items:
            # item = {'img_path': ..., 'anns': [...]}
            try:
                tf_example = create_tf_example(item['img_path'], item['anns'])
                writer.write(tf_example.SerializeToString())
                written_count += 1
            except Exception as e:
                print(f"Error processing {item['img_path']}: {e}")
    return written_count

def main():
    parser = argparse.ArgumentParser(description="Convert dataset to sharded TFRecords")
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--num_shards', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=26)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    # Discover image files and match with labels
    image_files = glob.glob(os.path.join(args.input_dir, "*.jpg"))
    
    all_items = []
    for img_path in image_files:
        # Template: Load your annotations here (from JSON, XML, or TXT)
        # item = {'img_path': img_path, 'anns': [{'bbox': [y1, x1, y2, x2], 'cls': label}]}
        pass
    
    if not all_items:
        print(f"No images found in {args.input_dir}")
        return

    items_per_shard = len(all_items) // args.num_shards
    sharded_items = []
    
    for i in range(args.num_shards):
        start_idx = i * items_per_shard
        end_idx = start_idx + items_per_shard if i < args.num_shards - 1 else len(all_items)
        sharded_items.append((i, all_items[start_idx:end_idx], args.output_dir, args.num_shards))

    print(f"Writing {args.num_shards} shards using {args.num_workers} workers...")
    
    total_written = 0
    with multiprocessing.Pool(args.num_workers) as pool:
        for count in tqdm(pool.imap_unordered(process_shard, sharded_items), total=args.num_shards):
            total_written += count
            
    print(f"Done. Successfully wrote {total_written} records.")

if __name__ == '__main__':
    main()
