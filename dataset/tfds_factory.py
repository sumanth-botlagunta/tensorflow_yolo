"""
TFDS builder/loader.
"""
import tensorflow_datasets as tfds
import tensorflow as tf

def load_tfds(dataset_name, split, download=True):
    """
    Loads a dataset from TFDS.
    """
    dataset = tfds.load(dataset_name, split=split, with_info=False, download=download)
    return dataset
