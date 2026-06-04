"""
TFRecord label map decoder.
"""
from dataset.tf_example_decoder import TFExampleDecoder
import tensorflow as tf

class TFExampleLabelMapDecoder(TFExampleDecoder):
    """Decodes TFRecords and maps classes using a label map."""
    def __init__(self, label_map_path, class_remap_path=None, **kwargs):
        super().__init__(**kwargs)
        self.label_map_path = label_map_path
        self.class_remap_path = class_remap_path
        # Lookup table will be initialized during dataset build
        self.table = None

    def set_table(self, keys, values):
        """Initializes the lookup table."""
        initializer = tf.lookup.KeyValueTensorInitializer(keys, values)
        self.table = tf.lookup.StaticHashTable(initializer, default_value=-1)

    def decode(self, record):
        """Parses record and applies class mapping."""
        decoded = super().decode(record)
        if self.table is not None:
            decoded['groundtruth_classes'] = self.table.lookup(decoded['groundtruth_classes'])
        return decoded
