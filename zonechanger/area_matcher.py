import cv2
import numpy as np
import torch

def convert_tensor_to_opencv_format(tensor):
    """Convert a tensor image to a format compatible with OpenCV."""
    if tensor.is_cuda:
        tensor = tensor.cpu()
    return np.transpose(tensor.numpy(), (1, 2, 0))

def detect_connected_components(mask, kernel_size=3):
    """Identify connected components in a binary mask and return bounding boxes."""
    if mask.ndim == 3 and mask.shape[2] == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
    if mask.dtype != np.uint8:
        mask = (mask * 255).clip(0, 255).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = [
        (stats[i, cv2.CC_STAT_LEFT],
         stats[i, cv2.CC_STAT_TOP],
         stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH],
         stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, num_labels)
    ]
    return regions, mask

def calculate_bounding_box_of_points(point_set):
    """Compute the bounding box around a given set of points."""
    if point_set.numel() == 0:
        return None
    x_min = torch.min(point_set[:, 0])
    y_min = torch.min(point_set[:, 1])
    x_max = torch.max(point_set[:, 0])
    y_max = torch.max(point_set[:, 1])
    return (int(x_min.item()), int(y_min.item()), int(x_max.item()), int(y_max.item()))

def find_matching_bounding_box(points_a, points_b, target_region):
    """Find the corresponding bounding box of points in two point sets."""
    in_region = (points_a[:, 0] >= target_region[0]) & (points_a[:, 0] <= target_region[2]) & \
                (points_a[:, 1] >= target_region[1]) & (points_a[:, 1] <= target_region[3])
    
    matched_a = points_a[in_region]
    matched_b = points_b[in_region]
    
    region_a = calculate_bounding_box_of_points(matched_a)
    region_b = calculate_bounding_box_of_points(matched_b)
    return region_a, region_b

def extract_matching_regions(error_map, current_points, reference_points):
    """Find matching regions between two sets of points based on an error map."""
    error_map = error_map.repeat(3, 1, 1)
    error_map = (error_map > 0).float()
    error_map_cv = convert_tensor_to_opencv_format(error_map)
    current_regions, _ = detect_connected_components(error_map_cv)
    
    matched_curr_regions, matched_ref_regions = [], []
    for region in current_regions:
        curr_region, ref_region = find_matching_bounding_box(current_points, reference_points, region)
        if ref_region is not None:
            matched_curr_regions.append(curr_region)
            matched_ref_regions.append(ref_region)
    
    return matched_curr_regions, matched_ref_regions
