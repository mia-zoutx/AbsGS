import torch
import numpy as np
from kornia import create_meshgrid
from zonechanger.error_metrics import compute_ssim as structural_similarity, compute_psnr as peak_signal_noise_ratio, compute_mse as mean_squared_error

def compute_cone_geometry(apex_point, base_center, base_radius):
    """Compute the direction, height, and angle of cone given its apex, base center, and base radius."""
    height = torch.norm(apex_point - base_center)
    slant_height = torch.sqrt(height**2 + base_radius**2)
    half_angle = torch.atan(base_radius / height)
    angle_cosine = torch.cos(half_angle)
    direction_vec = base_center - apex_point
    direction_vec = direction_vec / torch.norm(direction_vec)
    
    return direction_vec, height, angle_cosine

def is_point_in_cone(points, apex, dir_vec, angle_cos, height_limit):
    """Check if the points are inside a cone defined by apex, direction, and height limit."""
    dir_normalized = dir_vec / torch.norm(dir_vec)
    point_vectors = points - apex
    vec_lengths = torch.norm(point_vectors, dim=1)
    vec_normalized = point_vectors / vec_lengths.unsqueeze(1)
    dot_products = torch.sum(vec_normalized * dir_normalized, dim=1)
    angle_mask = dot_products >= angle_cos
    height_mask = vec_lengths <= height_limit
    return angle_mask & height_mask

def get_points_inside_cones(current_cam_pos, volume_zones, gs_xyz, gs_opacity):
    """Determine which points are inside the cones defined by the camera and volume zones."""
    front_mask = torch.zeros(gs_xyz.shape[0], dtype=torch.bool, device="cuda")
    inner_mask = torch.zeros(gs_xyz.shape[0], dtype=torch.bool, device="cuda")
    
    for zone in volume_zones:
        single_front, single_inner = compute_cone_points(
            current_cam_pos.cuda(), zone.cuda(), gs_xyz.cuda(), gs_opacity
        )
        front_mask = torch.logical_or(front_mask, single_front)
        inner_mask = torch.logical_or(inner_mask, single_inner)
    
    return front_mask, inner_mask

def compute_cone_points(current_cam_pos, zone, gs_xyz, gs_opacity):
    """Helper function to compute if points fall inside a specific cone region."""
    base_mid = torch.tensor([
        (zone[0] + zone[3]) / 2,
        (zone[1] + zone[4]) / 2,
        (zone[2] + zone[5]) / 2
    ], device="cuda")
    
    radius = torch.min(torch.cat([
        torch.abs(torch.tensor([zone[0] - zone[3]], device="cuda")),
        torch.abs(torch.tensor([zone[1] - zone[4]], device="cuda")),
        torch.abs(torch.tensor([zone[2] - zone[5]], device="cuda"))
    ])) / 2
    
    dist_to_base = torch.sqrt(
        (gs_xyz[:, 0] - base_mid[0])**2 +
        (gs_xyz[:, 1] - base_mid[1])**2 +
        (gs_xyz[:, 2] - base_mid[2])**2
    ).cuda()
    inner_mask = dist_to_base <= radius
    
    dir_vec, height, angle_cos = compute_cone_geometry(current_cam_pos, base_mid, radius)
    front_mask = is_point_in_cone(gs_xyz, current_cam_pos, dir_vec, angle_cos, height)
    
    d = height - radius
    if d > 0:
        dist_to_cam = torch.sqrt(
            (gs_xyz[:, 0] - current_cam_pos[0])**2 +
            (gs_xyz[:, 1] - current_cam_pos[1])**2 +
            (gs_xyz[:, 2] - current_cam_pos[2])**2
        ).cuda()
        dist_mask = dist_to_cam <= d
        front_mask = torch.logical_and(front_mask, dist_mask)
    
    return front_mask, inner_mask

def intersect_rays(ray_set_a, ray_set_b):
    """Find the intersection points of two sets of rays."""
    ray_set_a = ray_set_a.cuda()
    ray_set_b = ray_set_b.cuda()
    origin_a, dir_a = ray_set_a[:, :3], ray_set_a[:, 3:]
    origin_b, dir_b = ray_set_b[:, :3], ray_set_b[:, 3:]
    cross_prod = torch.cross(dir_a, dir_b, dim=1)
    
    t_a_numerator = torch.sum(torch.cross(origin_b - origin_a, dir_b, dim=1) * cross_prod, dim=1)
    t_a_denominator = torch.sum(cross_prod * cross_prod, dim=1)
    t_a = t_a_numerator / t_a_denominator
    
    t_b_numerator = torch.sum(torch.cross(origin_a - origin_b, dir_a, dim=1) * cross_prod, dim=1)
    t_b_denominator = torch.sum(cross_prod * cross_prod, dim=1)
    t_b = t_b_numerator / t_b_denominator
    
    intersect_a = origin_a + t_a.view(-1, 1) * dir_a
    intersect_b = origin_b + t_b.view(-1, 1) * dir_b * (-1)
    return torch.cat((intersect_a, intersect_b), dim=0)

def compute_3d_zone_from_regions(current_cam, ref_cam, current_region, ref_region):
    """Calculate the 3D bounding zone from two corresponding regions in different cameras."""
    current_rays = current_cam.rays.squeeze(0).permute(1, 2, 0).cuda()
    ref_rays = ref_cam.rays.squeeze(0).permute(1, 2, 0).cuda()
    
    def gather_rays_for_region(rays, region):
        top = rays[region[1], region[0]:region[2]]
        bottom = rays[region[3]-1, region[0]:region[2]]
        left = rays[region[1]:region[3], region[0]]
        right = rays[region[1]:region[3], region[2]-1]
        return torch.cat([top, bottom, left, right], dim=0)
    
    current_region_rays = gather_rays_for_region(current_rays, current_region)
    ref_region_rays = gather_rays_for_region(ref_rays, ref_region)
    
    if current_region_rays.numel() == 0 or ref_region_rays.numel() == 0:
        return None
    
    diff_count = current_region_rays.shape[0] - ref_region_rays.shape[0]
    if diff_count > 0:
        ref_region_rays = torch.cat([ref_region_rays, ref_region_rays[0].repeat(diff_count, 1)])
    elif diff_count < 0:
        current_region_rays = torch.cat([current_region_rays, current_region_rays[0].repeat(-diff_count, 1)])
    
    intersections = intersect_rays(current_region_rays, ref_region_rays)
    min_coords, _ = torch.min(intersections, dim=0)
    max_coords, _ = torch.max(intersections, dim=0)
    return torch.cat([min_coords, max_coords])

def project_regions_to_3d_space(current_cam, ref_cam, current_regions, ref_regions):
    """Project regions from two cameras to 3D space."""
    volume_zones = []
    for reg_current, reg_ref in zip(current_regions, ref_regions):
        area_current = (reg_current[2] - reg_current[0]) * (reg_current[3] - reg_current[1])
        area_ref = (reg_ref[2] - reg_ref[0]) * (reg_ref[3] - reg_ref[1])
        if area_current > 0 and area_ref > 0:
            zone = compute_3d_zone_from_regions(current_cam, ref_cam, reg_current, reg_ref)
            if zone is not None:
                volume_zones.append(zone)
    return volume_zones
