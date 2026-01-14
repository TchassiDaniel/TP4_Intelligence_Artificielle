"""
This module contains functions to generate synthetic data for model training
and testing, simulating both 2D medical images and 3D volumetric scans.
"""
import numpy as np

def generate_synthetic_medical_data(num_samples=100, img_size=128):
    """
    Generates synthetic 2D data simulating medical images with binary masks.

    This function creates images with a noisy background and adds 1 to 3
    circular "objects" (simulating cells or tumors) to both the image and
    the corresponding mask.

    Args:
        num_samples (int): The number of image/mask pairs to generate.
        img_size (int): The height and width of the images and masks.

    Returns:
        tuple: A tuple containing:
            - X (np.ndarray): A batch of synthetic images of shape
              (num_samples, img_size, img_size, 1).
            - Y (np.ndarray): A batch of corresponding binary masks of shape
              (num_samples, img_size, img_size, 1).
    """
    np.random.seed(42)
    
    X = np.zeros((num_samples, img_size, img_size, 1), dtype=np.float32)
    Y = np.zeros((num_samples, img_size, img_size, 1), dtype=np.float32)
    
    for i in range(num_samples):
        img = np.random.normal(0.3, 0.1, (img_size, img_size))
        mask = np.zeros((img_size, img_size))
        
        num_objects = np.random.randint(1, 4)
        for _ in range(num_objects):
            center_x = np.random.randint(20, img_size - 20)
            center_y = np.random.randint(20, img_size - 20)
            radius = np.random.randint(8, 20)
            
            y_grid, x_grid = np.ogrid[:img_size, :img_size]
            circle_mask = (x_grid - center_x)**2 + (y_grid - center_y)**2 <= radius**2
            
            img[circle_mask] += np.random.normal(0.5, 0.1)
            mask[circle_mask] = 1
        
        img = np.clip(img, 0, 1)
        
        X[i, ..., 0] = img
        Y[i, ..., 0] = mask
    
    return X, Y

def generate_synthetic_volumetric_data(num_samples=50, depth=32, height=32, width=32):
    """
    Generates synthetic 3D volumetric data simulating medical scans (CT, MRI).

    This function creates 3D volumes with a noisy background. For a portion of
    the samples, it adds a spherical "anomaly" to simulate a tumor or lesion,
    assigning a class label of 1 (anomaly) or 0 (normal).

    Args:
        num_samples (int): The number of volumes to generate.
        depth (int): The depth of the volumes.
        height (int): The height of the volumes.
        width (int): The width of the volumes.

    Returns:
        tuple: A tuple containing:
            - X (np.ndarray): A batch of synthetic volumes of shape
              (num_samples, depth, height, width, 1).
            - Y (np.ndarray): A batch of corresponding integer class labels
              of shape (num_samples,).
    """
    np.random.seed(42)
    
    X = np.zeros((num_samples, depth, height, width, 1), dtype=np.float32)
    Y = np.zeros(num_samples, dtype=np.int32)
    
    for i in range(num_samples):
        class_label = np.random.randint(0, 2)
        Y[i] = class_label
        
        volume = np.random.normal(0.3, 0.1, (depth, height, width))
        
        if class_label == 1:
            center_d = np.random.randint(depth // 4, 3 * depth // 4)
            center_h = np.random.randint(height // 4, 3 * height // 4)
            center_w = np.random.randint(width // 4, 3 * width // 4)
            radius = np.random.randint(max(3, depth // 8), max(5, depth // 4))
            
            d_grid, h_grid, w_grid = np.ogrid[:depth, :height, :width]
            sphere_mask = ((d_grid - center_d)**2 + 
                           (h_grid - center_h)**2 + 
                           (w_grid - center_w)**2) <= radius**2
            
            volume[sphere_mask] += np.random.normal(0.5, 0.1)
        
        volume = np.clip(volume, 0, 1)
        X[i, ..., 0] = volume
    
    return X, Y
