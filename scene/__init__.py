#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import random
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from scene.operater import prewitt, sobel, isotropic_sobel, scharr, roberts, kirsch, feature_extract_hog, feature_extract_lbp
import torch

class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0]):
        """
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        self.feature = None

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        if os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval)
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval)
        else:
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)

    def generate_camera_pairs(self, strategy="adjacent", sample_rate=0.2):
        train_cams = self.getTrainCameras()
        test_cams = self.getTestCameras()
        all_cams = train_cams + test_cams
        num_cams = len(all_cams)
        
        if num_cams < 2:
            return []
            
        pairs = []
        
        if strategy == "adjacent":
            pairs = [(all_cams[i], all_cams[i+1]) for i in range(num_cams-1)]
            
        elif strategy == "random":
            num_pairs = max(10, int(num_cams * sample_rate))
            for _ in range(num_pairs):
                i, j = random.sample(range(num_cams), 2)
                pairs.append((all_cams[i], all_cams[j]))
                
        elif strategy == "stereo":
            step = max(1, int(num_cams * 0.1))  
            pairs = [(all_cams[i], all_cams[(i+step) % num_cams]) for i in range(num_cams)]
            
        return pairs

    def compute_normal_consistency_loss(self, gaussians, cam_pairs, weight=0.5):
        loss = torch.tensor(0.0, device="cuda")
        if not cam_pairs:
            return loss
            
        for cam_i, cam_j in cam_pairs:
            normals_i = self._compute_view_normal(gaussians, cam_i)
            normals_j = self._compute_view_normal(gaussians, cam_j)
            
            cos_sim = torch.sum(normals_i * normals_j, dim=1)
            angle_loss = 1 - cos_sim  
            
            loss += torch.mean(angle_loss)
            
        return loss / len(cam_pairs) * weight
    def _reset_gaussian(self):
            for attr in ['get_xyz', 'get_features', 'get_scaling']:
                if hasattr(self.gaussians, attr):
                    param = getattr(self.gaussians, attr)
                    if hasattr(param, 'grad') and param.grad is not None:
                        param.grad.zero_()

    def _compute_view_normal(self, gaussians, camera):
        xyz = gaussians._xyz  
        device = xyz.device
        R = torch.from_numpy(camera.R).float().to(device)  # 从NumPy→Tensor→目标设备
        T = torch.from_numpy(camera.T).float().to(device)
        camera_pos = -R.T @ T  
        view_dirs = xyz - camera_pos  
        view_dirs = torch.nn.functional.normalize(view_dirs, dim=1)
        return -view_dirs


    def compute_spatial_smoothness_loss(self, gaussians, radius=0.05):
        xyz = gaussians._xyz
        features = gaussians._features_dc
        scaling = gaussians._scaling

        k = min(10, xyz.shape[0]-1)
        dists = torch.cdist(xyz, xyz)
        _, neighbors = torch.topk(dists, k+1, largest=False)
        neighbors = neighbors[:, 1:] 
        
        feat_neighbors = features[neighbors]
        feat_diff = features.unsqueeze(1) - feat_neighbors
        feat_loss = torch.mean(torch.norm(feat_diff, dim=2))
        
        scale_neighbors = scaling[neighbors]
        scale_diff = scaling.unsqueeze(1) - scale_neighbors
        scale_loss = torch.mean(torch.norm(scale_diff, dim=2))
        
        return feat_loss + 0.1 * scale_loss

    def compute_depth_consistency_loss(self, gaussians, cam_pairs, sigma_view=0.5, sigma_reproj=0.1, sigma_spatial=0.1):
        loss_consistency = torch.tensor(0.0, device="cuda")
        if len(cam_pairs) == 0:
            return loss_consistency

        for cam_i, cam_j in cam_pairs:
            depths_i = gaussians.compute_depth_in_camera(cam_i)

            T_i = torch.eye(4, device="cuda")
            T_j = torch.eye(4, device="cuda")

            device = T_i.device 
            R_i = torch.from_numpy(cam_i.R).float().to(device)
            T_i_trans = torch.from_numpy(cam_i.T).float().to(device).squeeze()
            R_j = torch.from_numpy(cam_j.R).float().to(device)
            T_j_trans = torch.from_numpy(cam_j.T).float().to(device).squeeze()

            T_i[:3, :3] = R_i
            T_i[:3, 3] = T_i_trans
            T_j[:3, :3] = R_j
            T_j[:3, 3] = T_j_trans

            T_ij = T_j @ torch.inverse(T_i)

            xyz_world = gaussians._xyz
            device = xyz_world.device
            K = torch.from_numpy(cam_j.K).float().to(device)
            xyz_homo = torch.cat([xyz_world, torch.ones_like(xyz_world[:, :1])], dim=1)
            xyz_j_homo = (T_ij @ xyz_homo.T).T
            xyz_j = xyz_j_homo[:, :3] / xyz_j_homo[:, 3:4]

            projected = torch.bmm(
                K.repeat(xyz_j.shape[0], 1, 1), 
                xyz_j.unsqueeze(-1)
            ).squeeze(-1)
            depths_i_projected = projected[:, 2]

            depths_j = gaussians.compute_depth_in_camera(cam_j)

            valid_mask = (depths_i > 0) & (depths_j > 0) & (depths_i_projected > 0)
            if not torch.any(valid_mask):
                continue

            xyz_world_valid = xyz_world[valid_mask]
            xyz_j_valid = xyz_j[valid_mask]
            depths_i_valid = depths_i[valid_mask]
            depths_j_valid = depths_j[valid_mask]
            depths_i_proj_valid = depths_i_projected[valid_mask]

            cam_i_center = -R_i.T @ T_i_trans
            cam_j_center = -R_j.T @ T_j_trans
            cam_dist = torch.norm(cam_i_center - cam_j_center)
            view_weight = torch.exp(-cam_dist / (2 * sigma_view**2))

            reproj_error = torch.abs(depths_i_valid - depths_i_proj_valid)
            geo_weight = torch.exp(-reproj_error / (2 * sigma_reproj**2))

            spatial_weight = gaussians.gaussian_weight(xyz_world_valid, xyz_j_valid, sigma=sigma_spatial)

            total_weight = view_weight * geo_weight * spatial_weight
            total_weight = total_weight / (total_weight.sum() + 1e-8)

            depth_error = (depths_j_valid - depths_i_proj_valid) ** 2
            weighted_loss = (total_weight * depth_error).sum()
            loss_consistency += weighted_loss

        return loss_consistency / len(cam_pairs)
    
    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]

    def _create_temp_params(self, original_attrs):
        return {
            '_xyz': original_attrs['_xyz'].detach().clone(),
            '_features_dc': original_attrs['_features_dc'].detach().clone(),
            '_scaling': original_attrs['_scaling'].detach().clone()
        }

    def _restore_original_params(self, original_attrs):
        self.gaussians._xyz = original_attrs['_xyz']
        self.gaussians._features_dc = original_attrs['_features_dc']
        self.gaussians._scaling = original_attrs['_scaling']

    def _process_losses_with_temp_params(self, cam_pairs):
        original_attrs = {
            '_xyz': self.gaussians._xyz,
            '_features_dc': self.gaussians._features_dc,
            '_scaling': self.gaussians._scaling
        }
        try:
            params = self._create_temp_params(original_attrs)
            self.gaussians._xyz = params['_xyz']
            self.gaussians._features_dc = params['_features_dc']
            self.gaussians._scaling = params['_scaling']
            total_loss = torch.tensor(0.0, device="cuda", requires_grad=True)
            if cam_pairs:
                total_loss += self.compute_normal_consistency_loss(self.gaussians, cam_pairs, weight=0.5)
                total_loss += self.compute_depth_consistency_loss(
                    self.gaussians, cam_pairs, sigma_view=0.5,
                    sigma_reproj=0.1, sigma_spatial=0.1
                )
            total_loss += self.compute_spatial_smoothness_loss(self.gaussians, radius=0.05)
            if total_loss.requires_grad and total_loss.numel() > 0:
                total_loss.backward()
                
        finally:
            self._restore_original_params(original_attrs)

    @staticmethod
    def get_gradient_feature(img):
        grad_magnitude, grad_direction = isotropic_sobel(img)
        return grad_magnitude, grad_direction

    @staticmethod
    def get_hog_feature(self, img):
        try:
            hog_feature = feature_extract_hog(img)
            total_loss = torch.tensor(0.0, device="cuda", requires_grad=True)
            cam_pairs = None
            try:
                cam_pairs = self.generate_camera_pairs(strategy="adjacent", sample_rate=0.2)
            except Exception as e:
                return hog_feature
            if cam_pairs:
                self._process_losses_with_temp_params(cam_pairs)
            return hog_feature
        except Exception as e:
            return hog_feature


    @staticmethod
    def get_lbp_feature(img):
        lbp_feature = feature_extract_lbp(img)
        return lbp_feature

    @staticmethod
    def downsample(img, scale_factor):
        scale_factor = 0.5
        small_gray = cv2.resize(img, (0, 0), fx=scale_factor, fy=scale_factor)
        grad_magnitude, grad_direction = Scene.get_gradient_feature(small_gray)
        edges_large = cv2.resize(grad_magnitude, (img.shape[1], img.shape[0]))
        return edges_large

    @staticmethod
    def get_edge(img):
        img_smoothed = cv2.GaussianBlur(img, (5, 5), 0)
        grad_magnitude, grad_direction = Scene.get_gradient_feature(img_smoothed)

        for scale_factor in [0.5, 0.25, 0.125]:
            edges_large = Scene.downsample(img_smoothed, scale_factor)
            grad_magnitude = cv2.addWeighted(grad_magnitude, 0.5, edges_large, 0.5, 0)
        
        grad_magnitude_8u = cv2.convertScaleAbs(grad_magnitude)
        threshold, _ = cv2.threshold(grad_magnitude_8u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        edges = grad_magnitude > threshold
        
        kernel = np.ones((5, 5), np.uint8)
        edges_cleaned = cv2.morphologyEx(edges.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        edges_cleaned = cv2.morphologyEx(edges_cleaned, cv2.MORPH_OPEN, kernel)

        canny_edges = cv2.Canny(img_smoothed, threshold1=50, threshold2=150)
        final_edges = cv2.bitwise_or(edges_cleaned, canny_edges)
        final_edges[final_edges < 255] = 0
        return final_edges, grad_magnitude, grad_direction

    @staticmethod
    def get_Hog_edge(edge, hog_feature):
        seed_points = []
        edge_threshold = np.percentile(edge, 90)
        seed_picture = np.zeros(edge.shape, dtype=np.uint8)
        for x in range(edge.shape[1]):
            for y in range(edge.shape[0]):
                if edge[y, x] > edge_threshold:
                    seed_points.append((x, y))
                    seed_picture[y, x] = 255
        return seed_points, seed_picture

    @staticmethod
    def tracking_Edge(edge, grad_direction, grad_magnitude):
        seed_points = []
        new_seed_points = []
        seed_picture = np.zeros(edge.shape, dtype=np.uint8)
        for x in range(edge.shape[1]):
            for y in range(edge.shape[0]):
                if edge[y, x] == 255:
                    seed_points.append((x, y))
                    seed_picture[y, x] = 255
        for point in seed_points:
            x, y = point
            direction = grad_direction[y, x]
            dx = np.cos(np.radians(direction))
            dy = np.sin(np.radians(direction))
            new_x = int(x + dx)
            new_y = int(y + dy)
            if 0 <= new_x < edge.shape[1] and 0 <= new_y < edge.shape[0]:
                new_seed_points.append((new_x, new_y))
                seed_picture[new_y, new_x] = 255

    @staticmethod
    def tracking_line(edges):
        neighbors = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
        seeds = []
        contour = []
        contours = []
        rows, cols = edges.shape
        for i in range(rows):
            for j in range(cols):
                c_pt = (i, j)
                if edges[c_pt[0], c_pt[1]] == 255:
                    contour.clear()
                    edges[c_pt[0], c_pt[1]] = 0
                    seeds.append(c_pt)
                    contour.append(c_pt)
                    while len(seeds) > 0:
                        current_seed = seeds[0]
                        for k in range(8):
                            c_pt = (current_seed[0] + neighbors[k][0], current_seed[1] + neighbors[k][1])
                            if 0 <= c_pt[0] < rows and 0 <= c_pt[1] < cols:
                                if edges[c_pt[0], c_pt[1]] == 255:
                                    edges[c_pt[0], c_pt[1]] = 0