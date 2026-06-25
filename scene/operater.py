from skimage.feature import hog, local_binary_pattern
from skimage import exposure, color
import matplotlib.pyplot as plt
import cv2
import numpy as np


def prewitt(image):
    prewitt_kernel_x = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]],
                                dtype=np.float64)
    prewitt_kernel_y = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]],
                                dtype=np.float64)
    x = cv2.filter2D(image, cv2.CV_64F, prewitt_kernel_x)
    y = cv2.filter2D(image, cv2.CV_64F, prewitt_kernel_y)
    grad_magnitude = cv2.magnitude(x, y)
    grad_direction = cv2.phase(x, y, angleInDegrees=True)
    return grad_magnitude, grad_direction

def standardize_image_dimensions(image):
    """
    Processes input image to ensure it has 2 spatial dimensions (H, W) for HOG feature extraction.
    Handles batch dimensions, channel reordering, and color space conversion.
    
    Args:
        image: Input image array (may have batch dimension, varying channel orders, or multiple channels)
    
    Returns:
        2D numpy array (H, W) representing grayscale image
    
    Raises:
        ValueError: If final image dimensions are not 2D
    """
    # Remove batch dimension if present (4D input: (B, C, H, W) or (B, H, W, C))
    if image.ndim == 4:
        image = image.squeeze(0)  # Assumes batch size = 1
    
    # Reorder channels from (C, H, W) to (H, W, C) if needed (common in PyTorch)
    if image.ndim == 3 and image.shape[0] in [1, 3, 4]:  # Check if first dim is channel
        image = np.transpose(image, (1, 2, 0))
    
    # Convert multi-channel or single-channel 3D images to 2D grayscale
    if image.ndim == 3:
        channel_axis = -1  # Now channels are last (H, W, C)
        
        # Squeeze single-channel 3D to 2D (e.g., (H, W, 1) → (H, W))
        if image.shape[channel_axis] == 1:
            image = image.squeeze(channel_axis)
        
        # Convert RGB/RGBA to grayscale
        else:
            if image.shape[channel_axis] == 4:  # Handle RGBA
                image = color.rgba2rgb(image)
            image = color.rgb2gray(image)  # Result is (H, W)
    
    # Validate final dimensions
    if image.ndim != 2:
        raise ValueError(f"Processing failed. Expected 2D image, got {image.ndim}D.")
    
    return image

def sobel(image):
    x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    grad_magnitude = cv2.magnitude(x, y)
    grad_direction = cv2.phase(x, y, angleInDegrees=True)
    return grad_magnitude, grad_direction

def isotropic_sobel(img):
    Gx = np.array([[1, np.sqrt(2), 1],
                   [0, 0, 0],
                   [-1, -np.sqrt(2), -1]])

    Gy = np.array([[1, 0, -1],
                   [np.sqrt(2), 0, -np.sqrt(2)],
                   [1, 0, -1]])

    gradient_x = cv2.filter2D(img, -1, Gx)
    gradient_y = cv2.filter2D(img, -1, Gy)

    gradient_x = gradient_x.astype(np.float32)
    gradient_y = gradient_y.astype(np.float32)
    gradient_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    grad_direction = cv2.phase(gradient_x, gradient_y, angleInDegrees=True)

    return gradient_magnitude, grad_direction
def scharr(image):
    x = cv2.Scharr(image, cv2.CV_64F, 1, 0)
    y = cv2.Scharr(image, cv2.CV_64F, 0, 1)
    grad_magnitude = cv2.magnitude(x, y)
    grad_direction = cv2.phase(x, y, angleInDegrees=True)
    return grad_magnitude, grad_direction


def roberts(image):
    roberts_kernel_x = np.array([[1, 0], [0, -1]], dtype=np.float64)
    roberts_kernel_y = np.array([[0, 1], [-1, 0]], dtype=np.float64)
    x = cv2.filter2D(image, cv2.CV_64F, roberts_kernel_x)
    y = cv2.filter2D(image, cv2.CV_64F, roberts_kernel_y)
    grad_magnitude = cv2.magnitude(x, y)
    grad_direction = cv2.phase(x, y, angleInDegrees=True)
    return grad_magnitude, grad_direction


def kirsch(image):
    kirsch_kernels = [
        np.array([[5, 5, 5], [-3, 0, -3], [-3, -3, -3]],
                 dtype=np.float64),
        np.array([[5, 5, -3], [5, 0, -3], [-3, -3, -3]],
                 dtype=np.float64),
        np.array([[5, -3, -3], [5, 0, -3], [5, -3, -3]],
                 dtype=np.float64),
        np.array([[-3, -3, -3], [5, 0, -3], [5, 5, -3]],
                 dtype=np.float64),
        np.array([[-3, -3, -3], [-3, 0, -3], [5, 5, 5]],
                 dtype=np.float64),
        np.array([[-3, -3, -3], [-3, 0, 5], [-3, 5, 5]],
                 dtype=np.float64),
        np.array([[-3, -3, 5], [-3, 0, 5], [-3, -3, 5]],
                 dtype=np.float64),
        np.array([[-3, 5, 5], [-3, 0, 5], [-3, -3, -3]],
                 dtype=np.float64)
    ]
    gradient_magnitude = np.zeros_like(image, dtype=np.float64)
    gradient_direction = np.zeros_like(image, dtype=np.float64)
    directions = [0, 45, 90, 135, 180, 225, 270, 315]

    for i, kernel in enumerate(kirsch_kernels):
        response = cv2.filter2D(image, cv2.CV_64F, kernel)
        mask = response > gradient_magnitude
        gradient_magnitude[mask] = response[mask]
        gradient_direction[mask] = directions[i]

    return gradient_magnitude, gradient_direction




def feature_extract_hog(image):
    image = standardize_image_dimensions(image)
    # Convert RGB image to grayscale if it has 3 channels
    if image.ndim == 3 and image.shape[-1] == 3:
        image = color.rgb2gray(image)
    
    # Handle RGBA images by discarding alpha channel and converting to grayscale
    elif image.ndim == 3 and image.shape[-1] == 4:
        image = color.rgba2rgb(image)
        image = color.rgb2gray(image)
    
    # Extract HOG features from single-channel image
    ft, hogimage = hog(image, 
                       orientations=9, 
                       pixels_per_cell=(16,16), 
                       cells_per_block=(2, 2),
                       feature_vector=True, 
                       block_norm='L2-Hys', 
                       visualize=True)
    
    hogimage = exposure.rescale_intensity(hogimage, in_range=(0, 10))
    cam_pairs = [(image, hogimage)]
    return hogimage
    

def feature_extract_lbp(image2):
    radius = 3
    n_points = 8 * radius
    lbp = local_binary_pattern(image2, n_points, radius, method='uniform')
    return lbp