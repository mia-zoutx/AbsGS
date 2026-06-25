import torch
import random
import numpy as np
from kornia import create_meshgrid
from LightGlue.lightglue.utils import load_image, rbd
from zonechanger.error_metrics import compute_ssim, compute_psnr, compute_mse

def convert_coordinates_to_ndc(coord, size):
    """Convert pixel coordinates to normalized device coordinates."""
    return (coord * 2.0 + 1.0) / size - 1.0

def compute_error_map(img, gt_img, error_metric="diff"):
    """Compute the error map between two images using a specified error metric."""
    img_norm = img / (torch.mean(img) + 0.01)
    gt_norm = gt_img / (torch.mean(gt_img) + 0.01)
    
    error_func = {
        'diff': lambda x, y: torch.abs(x - y),
        'ssim': compute_ssim,
        'psnr': compute_psnr,
        'mse': compute_mse
    }.get(error_metric)
    
    if error_func is None:
        raise ValueError("Unsupported error metric!")
    
    error_map = error_func(img_norm, gt_norm)
    error_map = torch.sum(error_map, dim=0)
    threshold = torch.quantile(error_map, 0.4)
    error_mask = error_map > threshold
    kernel = (16, 16)
    step = (16, 16)
    pad_h = ((img.shape[1] + step[0] - 1) // step[0]) * step[0] - img.shape[1]
    pad_w = ((img.shape[2] + step[1] - 1) // step[1]) * step[1] - img.shape[2]
    
    error_mask = torch.nn.functional.pad(
        error_mask, (0, pad_w, 0, pad_h), mode='constant', value=0
    )
    patches = error_mask.unfold(0, kernel[0], step[0]).unfold(1, kernel[1], step[1])
    patch_sums = patches.sum(dim=(2, 3))
    significant = patch_sums > (kernel[0] * kernel[1] * 0.85)
    error_map = significant.repeat_interleave(kernel[0], dim=0).repeat_interleave(kernel[1], dim=1)
    error_map = error_map[:img.shape[1], :img.shape[2]].float()
    return error_map

def extract_image_features(img, extractor):
    """Extract features from the image using the specified extractor."""
    return extractor.extract(img)

def match_image_points(curr_img, ref_img, extractor, matcher, use_cv2=False):
    """Match points between two images using a feature extractor and matcher."""
    feats_curr = extract_image_features(curr_img, extractor)
    feats_ref = extract_image_features(ref_img, extractor)
    
    if not use_cv2:
        matches = matcher({'image0': feats_curr, 'image1': feats_ref})
    else:
        desc_curr = feats_curr["descriptors"].squeeze(0).detach().cpu().numpy()
        desc_ref = feats_ref["descriptors"].squeeze(0).detach().cpu().numpy()
        matches = matcher.match(desc_curr, desc_ref)
    
    feats_curr, feats_ref, matches = [rbd(x) for x in [feats_curr, feats_ref, matches]]
    match_pairs = matches['matches']
    points_curr = feats_curr['keypoints'][match_pairs[..., 0]]
    points_ref = feats_ref['keypoints'][match_pairs[..., 1]]
    
    return points_curr.cpu(), points_ref.cpu()

def compute_angle_mask(cam_directions, max_angle):
    """Compute a mask based on the angle between camera directions."""
    vectors = cam_directions
    norms = torch.norm(vectors, dim=1)
    cos_sim = torch.mm(vectors, vectors.T) / torch.ger(norms, norms)
    angles = torch.rad2deg(torch.acos(torch.clamp(cos_sim, -1, 1)))
    return (angles < max_angle) & (angles > 0)

def find_matching_views(scene, extractor, matcher, angle_thresh, use_cv2=False, min_points=100, select_num=3):
    """Find views in a scene that match based on the angle between camera rays."""
    for i in range(len(scene.getTrainCameras())):
        scene.train_cameras[1.0][i].original_image = scene.train_cameras[1.0][i].original_image.cpu()
    
    train_cams = scene.getTrainCameras()
    cam_rays = torch.stack([cam.rays.cpu() for cam in train_cams])
    cam_rays = cam_rays.permute(0, 1, 3, 4, 2).reshape(-1, *cam_rays.shape[2:4], cam_rays.shape[4])
    center_rays = cam_rays[:, cam_rays.shape[1]//2, cam_rays.shape[2]//2, :]
    angle_mask = compute_angle_mask(center_rays, angle_thresh)
    
    matched_views = []
    for i, curr_cam in enumerate(train_cams):
        valid_cams = [cam for cam, mask in zip(train_cams, angle_mask[i]) if mask]
        if not valid_cams:
            valid_cams = [curr_cam]
        
        selected = random.sample(valid_cams, min(select_num, len(valid_cams)))
        view_pairs = []
        for ref_cam in selected:
            pts_curr, pts_ref = match_image_points(
                curr_cam.original_image.cuda(), ref_cam.original_image.cuda(),
                extractor, matcher, use_cv2
            )
            view_pairs.append([pts_curr, pts_ref, train_cams.index(ref_cam)])
        
        matched_views.append(view_pairs)
    
    return matched_views

def init_rays_for_cameras(cameras):
    """Initialize ray data for each camera"""
    for cam_id, cam in enumerate(cameras):
        ray_data = 1
        if ray_data is not None:
            proj_inv = cam.projection_matrix.T.inverse()
            cam2world = cam.world_view_transform.T.inverse()
            grid = create_meshgrid(
                cam.image_height, cam.image_width, normalized_coordinates=False, device="cpu"
            )[0].cuda()
            
            x_coords = grid[..., 0]
            y_coords = grid[..., 1]
            ndc_y = convert_coordinates_to_ndc(y_coords, cam.image_height)
            ndc_x = convert_coordinates_to_ndc(x_coords, cam.image_width)
            
            ndc_cam = torch.cat([
                ndc_x.unsqueeze(-1),
                ndc_y.unsqueeze(-1),
                torch.ones_like(ndc_y.unsqueeze(-1)) * 1.0,
                torch.ones_like(ndc_y.unsqueeze(-1))
            ], dim=2)
            
            projected = ndc_cam @ proj_inv.T
            local_dir = projected / projected[..., 3:4]
            world_dir = local_dir[..., :3] @ cam2world[:3, :3].T
            
            cam.ray_origin = cam.camera_center.expand(world_dir.shape).permute(2, 0, 1).unsqueeze(0).cpu()
            cam.ray_dir = world_dir.permute(2, 0, 1).unsqueeze(0).cpu()
        else:
            cam.ray_origin = None
            cam.ray_dir = None

def initialize_rays(scene, res_scales=[1.0]):
    """Initialize rays for all cameras in the scene."""
    init_rays_for_cameras(scene.getTrainCameras())
    for res in res_scales:
        for cam in scene.train_cameras[res]:
            if cam.ray_origin is not None:
                cam.rays = torch.cat([cam.ray_origin, cam.ray_dir], dim=1)
