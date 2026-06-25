import random
import torch
import torchvision
import numpy as np
from random import randint
from torch import nn
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation

from LightGlue.lightglue import LightGlue, SuperPoint, DISK, SIFT

from zonechanger.volumetric_proj import get_points_inside_cones, project_regions_to_3d_space
from zonechanger.auxiliary_tools import compute_error_map, initialize_rays, find_matching_views
from zonechanger.area_matcher import extract_matching_regions

class SpatialPointUpdater:
    def __init__(self, scene, gaussian_model, feature_extractor_type="SuperPoint", matcher_type="LightGlue", fov_angle=45):
        """Initialize the spatial point manager with specified extractors and matchers."""
        self.feature_extractor = self.setup_feature_extractor(feature_extractor_type)
        self.point_matcher = self.setup_matcher(matcher_type)
        self.scene = scene
        self.cameras = scene.getTrainCameras()
        self.use_cv2_matcher = False
        self.gaussians = gaussian_model
        self.fov_angle = fov_angle
        self.scene_extent = self.scene.cameras_extent
        self.initialize()

    def setup_feature_extractor(self, extractor_type):
        """Set up the feature extractor based on the specified type."""
        extractors = {
            "SuperPoint": SuperPoint(max_num_keypoints=None),
            "DISK": DISK(max_num_keypoints=None),
            "SIFT": SIFT(max_num_keypoints=None)
        }
        if extractor_type not in extractors:
            raise ValueError("Unsupported feature extractor type!")
        return extractors[extractor_type].cuda()
    
    def setup_matcher(self, matcher_type):
        """Set up the matcher based on the specified type """
        matchers = {
            "LightGlue": LightGlue(features='superpoint', depth_confidence=0.9, width_confidence=0.95).cuda()
        }
        if matcher_type not in matchers:
            raise ValueError("Unsupported matcher type!")
        return matchers[matcher_type]
    
    def initialize(self):
        """Initialize the scene and paired views."""
        initialize_rays(self.scene)
        self.matched_view_pairs = find_matching_views(
            self.scene, self.feature_extractor, self.point_matcher, self.fov_angle, self.use_cv2_matcher
        )
        del self.feature_extractor
        del self.point_matcher
        torch.cuda.empty_cache()
        
    def find_adjacent_camera(self, target_cam):
        """Find the adjacent camera to a given target camera."""
        cam_idx = self.cameras.index(target_cam)
        pair_count = len(self.matched_view_pairs[cam_idx])
        rand_idx = randint(0, pair_count - 1) if pair_count > 0 else -1
        return cam_idx, rand_idx
    
    def add_points(self, densify_grad_threshold, densify_grad_abs_threshold, min_opacity, size_threshold, viewpoint_cam, current_view_idx, sampled_idx, 
                  image, gt_image, add_in_center=False, error_function="diff"):
        """Add new points based on error map and densification thresholds."""
        current_points, reference_points, reference_view_idx = self.matched_view_pairs[current_view_idx][sampled_idx]
        error_map = compute_error_map(image, gt_image, error_function)
        current_regions, reference_regions = extract_matching_regions(error_map, current_points.cuda(), reference_points.cuda())
        volume_zones = project_regions_to_3d_space(viewpoint_cam, self.cameras[reference_view_idx], current_regions, reference_regions)
        
        if volume_zones:
            self.densify_and_prune_spatial_points(densify_grad_threshold, densify_grad_abs_threshold, 0.005, self.scene_extent, size_threshold, volume_zones)
    
    def densify_and_clone_points(self, gradients, grad_threshold, scene_extent, volume_zones, grad_ratio=0.5):
        """Clone points based on gradient thresholds and density restrictions."""
        grad_mask = torch.norm(gradients, dim=-1) >= grad_threshold
        scale_mask = torch.max(self.gaussians.get_scaling, dim=1).values <= self.gaussians.percent_dense * scene_extent
        selected_mask = torch.logical_and(grad_mask, scale_mask)
        
        zone_mask = self.get_points_mask_in_zones(volume_zones)
        zone_scale_mask = torch.logical_and(zone_mask, scale_mask)
        lower_grad_mask = torch.norm(gradients, dim=-1) >= (grad_threshold * grad_ratio)
        zone_lower_mask = torch.logical_and(lower_grad_mask, zone_scale_mask)
        
        selected_mask = torch.logical_or(selected_mask, zone_lower_mask)
        extra_mask = torch.logical_and(torch.norm(gradients, dim=-1) < grad_threshold, zone_lower_mask)
        
        new_xyz = self.gaussians._xyz[selected_mask]
        new_features_dc = self.gaussians._features_dc[selected_mask]
        new_features_rest = self.gaussians._features_rest[selected_mask]
        new_opacities = self.gaussians._opacity[selected_mask]
        new_scaling = self.gaussians._scaling[selected_mask]
        new_rotation = self.gaussians._rotation[selected_mask]
        
        self.gaussians.densification_postfix(new_xyz, new_features_dc, new_features_rest, 
                                             new_opacities, new_scaling, new_rotation)
        return extra_mask
    
    def densify_and_split_points(self, gradients, grad_threshold, scene_extent, volume_zones, grad_ratio=0.5, N=2):
        """Split points based on gradient thresholds and volume zone conditions."""
        init_count = self.gaussians.get_xyz.shape[0]
        padded_grad = torch.zeros(init_count, device="cuda")
        padded_grad[:gradients.shape[0]] = gradients.squeeze()
        
        grad_mask = padded_grad >= grad_threshold
        scale_mask = torch.max(self.gaussians.get_scaling, dim=1).values > self.gaussians.percent_dense * scene_extent
        selected_mask = torch.logical_and(grad_mask, scale_mask)
        
        zone_mask = self.get_points_mask_in_zones(volume_zones)
        zone_scale_mask = torch.logical_and(scale_mask, zone_mask)
        lower_grad_mask = padded_grad >= (grad_threshold * grad_ratio)
        zone_lower_mask = torch.logical_and(lower_grad_mask, zone_scale_mask)
        
        selected_mask = torch.logical_or(selected_mask, zone_lower_mask)
        extra_mask = torch.logical_and(padded_grad < grad_threshold, zone_lower_mask)
        
        stds = self.gaussians.get_scaling[selected_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rotations = build_rotation(self.gaussians._rotation[selected_mask]).repeat(N, 1, 1)
        
        new_xyz = torch.bmm(rotations, samples.unsqueeze(-1)).squeeze(-1) + self.gaussians.get_xyz[selected_mask].repeat(N, 1)
        new_scaling = self.gaussians.scaling_inverse_activation(
            self.gaussians.get_scaling[selected_mask].repeat(N, 1) / (0.8 * N)
        )
        new_rotation = self.gaussians._rotation[selected_mask].repeat(N, 1)
        new_features_dc = self.gaussians._features_dc[selected_mask].repeat(N, 1, 1)
        new_features_rest = self.gaussians._features_rest[selected_mask].repeat(N, 1, 1)
        new_opacity = self.gaussians._opacity[selected_mask].repeat(N, 1)
        
        self.gaussians.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation)
        
        prune_filter = torch.cat((selected_mask, torch.zeros(
            N * selected_mask.sum(), device="cuda", dtype=bool
        )))
        self.gaussians.prune_points(prune_filter)
        return extra_mask
    
    def densify_and_prune_spatial_points(self, max_grad, max_grad_abs, min_opacity, extent, max_screen_size, volume_zones):
        """Perform local densification and pruning based on gradients and opacity."""
        gradients = self.gaussians.xyz_gradient_accum / self.gaussians.denom
        gradients[gradients.isnan()] = 0.0
        extra_add_num = 0

        grads_abs = self.gaussians.xyz_gradient_accum_abs / self.gaussians.denom
        grads_abs[grads_abs.isnan()] = 0.0
        
        if volume_zones:
            clone_extra = self.densify_and_clone_points(gradients, max_grad, extent, volume_zones)
            split_extra = self.densify_and_split_points(grads_abs, max_grad_abs, extent, volume_zones)
            extra_add_num = int(torch.sum(clone_extra)) + int(torch.sum(split_extra))
        else:
            self.gaussians.densify_and_clone(gradients, max_grad, extent)
            self.gaussians.densify_and_split(grads_abs, max_grad_abs, extent)
        
        prune_mask = (self.gaussians.get_opacity < min_opacity).squeeze()
        if extra_add_num != 0:
            values, indices = torch.topk(self.gaussians._opacity.squeeze(), extra_add_num, dim=0, largest=False)
            extra_threshold = values[-1]
            extra_prune_mask = torch.where(self.gaussians._opacity.squeeze() <= extra_threshold, True, False)
            prune_mask = torch.logical_or(prune_mask, extra_prune_mask)
        
        if max_screen_size:
            big_vs = self.gaussians.max_radii2D > max_screen_size
            big_ws = self.gaussians.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_vs), big_ws)
        
        self.gaussians.prune_points(prune_mask)
        torch.cuda.empty_cache()
    
    def calibrate_points(self, densify_grad_threshold, viewpoint_cam, current_view_idx, sampled_idx, 
                        image, gt_image, error_function="diff"):
        """Calibrate points based on error map and zones."""
        current_points, reference_points, reference_view_idx = self.matched_view_pairs[current_view_idx][sampled_idx]
        error_map = compute_error_map(image, gt_image, error_function)
        current_regions, reference_regions = extract_matching_regions(error_map, current_points.cuda(), reference_points.cuda())
        volume_zones = project_regions_to_3d_space(viewpoint_cam, self.cameras[reference_view_idx], current_regions, reference_regions)
        
        if volume_zones:
            self.reset_localized_points(viewpoint_cam.camera_center, volume_zones)
    
    def reset_localized_points(self, current_cam_pos, volume_zones, top_ratio=0.7):
        """Reset localized points based on opacity and volume zones."""
        gs_xyz = self.gaussians._xyz
        gs_opacity = self.gaussians._opacity
        in_front_mask, inside_mask = get_points_inside_cones(current_cam_pos, volume_zones, gs_xyz, gs_opacity)
        
        inside_points_num = self.gaussians._opacity.squeeze()[inside_mask].shape[0]
        if inside_points_num != 0:
            k = int(inside_points_num * top_ratio)
            values, indices = torch.topk(self.gaussians._opacity.squeeze()[inside_mask], k, dim=0, largest=True)
            if values.shape[0] != 0:
                reset_threshold = values[-1]
                reset_points_mask = torch.where(self.gaussians._opacity.squeeze() >= reset_threshold, True, False)
                reset_points_mask = torch.logical_and(in_front_mask, reset_points_mask)
                self.gaussians._opacity[reset_points_mask] = inverse_sigmoid(0.01 * torch.ones((self.gaussians._opacity[reset_points_mask].shape[0], 1), device="cuda"))
    
    def get_points_mask_in_zones(self, regions):
        """Get a mask of points that are inside the given regions."""
        n_init_points = self.gaussians.get_xyz.shape[0]
        selected_pts_mask = torch.zeros(n_init_points, device="cuda", dtype=torch.bool)

        for region in regions:
            selected_pts_mask = torch.logical_or(selected_pts_mask, self.get_points_mask_for_region(region))
        
        return selected_pts_mask

    def get_points_mask_for_region(self, region):
        """Create a mask for points inside a given region."""
        xyz = self.gaussians.get_xyz
        selected_pts_maskx1 = torch.where(region[0] < xyz[:, 0], True, False)
        selected_pts_maskx2 = torch.where(xyz[:, 0] < region[3], True, False)
        selected_pts_masky1 = torch.where(region[1] < xyz[:, 1], True, False)
        selected_pts_masky2 = torch.where(xyz[:, 1] < region[4], True, False)
        selected_pts_maskz1 = torch.where(region[2] < xyz[:, 2], True, False)
        selected_pts_maskz2 = torch.where(xyz[:, 2] < region[5], True, False)
        
        selected_pts_mask = torch.logical_and(selected_pts_maskx1, selected_pts_maskx2)
        selected_pts_mask = torch.logical_and(selected_pts_mask, selected_pts_masky1)
        selected_pts_mask = torch.logical_and(selected_pts_mask, selected_pts_masky2)
        selected_pts_mask = torch.logical_and(selected_pts_mask, selected_pts_maskz1)
        selected_pts_mask = torch.logical_and(selected_pts_mask, selected_pts_maskz2)
        
        return selected_pts_mask
