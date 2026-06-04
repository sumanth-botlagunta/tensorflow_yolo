"""
Custom TensorBoard summaries and plotting.
"""
import os
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

SAVED_PLOTS = [
    'training_curves.png',
    'loss_breakdown.png',
    'lr_schedule.png',
    'gradient_norms.png',
    'confusion_matrix.png',
    'pr_curves.png',
    'ap_per_class.png',
    'throughput.png',
    'gpu_utilization.png',
]

def save_training_curves(train_losses, val_losses, metrics, output_dir):
    """Saves training curve plots."""
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    plt.plot(train_losses, label='Train Loss')
    if val_losses:
        plt.plot(val_losses, label='Val Loss')
        
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=150)
    plt.close()

def save_loss_breakdown(box_losses, cls_losses, dfl_losses, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    epochs = range(len(box_losses))
    plt.stackplot(epochs, box_losses, cls_losses, dfl_losses, 
                  labels=['Box Loss', 'Cls Loss', 'DFL Loss'])
                  
    plt.xlabel('Epoch')
    plt.ylabel('Loss components')
    plt.title('Loss Breakdown')
    plt.legend(loc='upper left')
    
    plt.savefig(os.path.join(output_dir, 'loss_breakdown.png'), dpi=150)
    plt.close()
