"""
DINOv3 ComfyUI Plugin

A ComfyUI plugin for DINOv3 feature extraction and similarity visualization.
Compatible with SAM3 data structures for seamless integration.

Nodes:
- DINOv3Loader: Load DINOv3 model
- DINOv3Process: Process image and extract features
- DINOv3PointCollector: Interactive point collection (SAM3 compatible)
- DINOv3Similarity: Generate similarity maps from points
"""

import torch
import torchvision.transforms as T
import numpy as np
import cv2
import os
import json
import io
import base64
from PIL import Image

import comfy.model_management


class DINOv3Loader:
    """
    Load DINOv3 model for feature extraction
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_path": ("STRING", {
                    "default": "/home/macoofi/dinov3/dinov3/backbone/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
                    "multiline": False,
                    "tooltip": "Path to DINOv3 repository"
                }),
                "model_name": ("STRING", {
                    "default": "dinov3_vitb16",
                    "multiline": False,
                    "tooltip": "Model name"
                }),
            }
        }
    
    RETURN_TYPES = ("DINOV3_MODEL",)
    RETURN_NAMES = ("DINOv3 Model",)
    FUNCTION = "load_model"
    CATEGORY = "DINOv3"

    def load_model(self, model_path, model_name):
        print(f"[DINOv3 Loader] Loading model from {model_path}")
        print(f"[DINOv3 Loader] Model name: {model_name}")
        
        try:
            # Build checkpoint path
            checkpoint_path = os.path.join(model_path)

            base_dir = os.path.dirname(os.path.abspath(__file__))
            dinov3_path = os.path.join(base_dir, "dinov3")
            # Load DINOv3 model
            model = torch.hub.load(
                repo_or_dir=dinov3_path,
                model=model_name,
                source="local",
                weights=checkpoint_path,
            )
            model.eval()
            
            # Move to GPU if available
            if torch.cuda.is_available():
                model = model.cuda()
                print(f"[DINOv3 Loader] Model loaded on GPU")
            else:
                print(f"[DINOv3 Loader] Model loaded on CPU")
            
            # Wrap model in a dict for easier handling
            model_data = {
                "model": model,
                "model_path": model_path,
                "model_name": model_name
            }
            
            return (model_data,)
            
        except Exception as e:
            print(f"[DINOv3 Loader] Error loading model: {e}")
            raise


class DINOv3Process:
    """
    Process image and extract DINOv3 features
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "dinov3_model": ("DINOV3_MODEL", {
                    "tooltip": "DINOv3 model from DINOv3Loader node"
                }),
                "image": ("IMAGE", {
                    "tooltip": "Input image to process"
                }),
                "resize": ("INT", {
                    "default": 640,
                    "min": 224,
                    "max": 1024,
                    "step": 16,
                    "display": "number",
                    "tooltip": "Image resize size (must be multiple of 16)"
                }),
                "auto_resize": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Automatically calculate optimal resize size"
                }),
            },
            "optional": {
                "positive_points": ("SAM3_POINTS_PROMPT", {
                    "tooltip": "Positive points from DINOv3PointCollector or SAM3 nodes"
                }),
                "negative_points": ("SAM3_POINTS_PROMPT", {
                    "tooltip": "Negative points from DINOv3PointCollector or SAM3 nodes"
                }),
            }
        }
    
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("Positive Feature Images", "Negative Feature Images", "Processed Image", "All Features")
    FUNCTION = "process"
    CATEGORY = "DINOv3"
    
    def process(self, dinov3_model, image, resize, auto_resize, positive_points=None, negative_points=None):
        print(f"[DINOv3 Process] Processing image...")
        
        model = dinov3_model["model"]
        
        # Convert ComfyUI image tensor to numpy
        # ComfyUI image: [B, H, W, C] in 0-1 range
        img_tensor = image[0]  # Take first image from batch
        img_np = (img_tensor.cpu().numpy() * 255).astype(np.uint8)
        
        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Calculate resize size
        if auto_resize:
            h, w = img_rgb.shape[:2]
            min_dim = min(h, w)
            # Ensure it's a multiple of 16
            optimal_size = (min_dim // 16) * 16
            resize = max(224, min(1024, optimal_size))
            print(f"[DINOv3 Process] Auto-resize to {resize}x{resize}")
        else:
            print(f"[DINOv3 Process] Manual resize to {resize}x{resize}")
        
        # Resize image
        img_resized = cv2.resize(img_rgb, (resize, resize), interpolation=cv2.INTER_AREA)
        print(f"[DINOv3 Process] Resized image shape: {img_resized.shape}")
        
        # Preprocess for DINOv3
        transform = T.Compose([
            T.ToPILImage(),
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
        
        # Add batch dimension and apply transform
        inp = transform(img_resized).unsqueeze(0)
        if torch.cuda.is_available():
            inp = inp.cuda()
        
        print(f"[DINOv3 Process] Input shape: {inp.shape}")
        
        # Extract features
        with torch.no_grad():
            features_dict = model.forward_features(inp)
            features = features_dict['x_norm_patchtokens'][0].cpu().numpy()
            print(f"[DINOv3 Process] Features shape: {features.shape}")
        
        # Calculate grid information
        num_patches = features.shape[0]
        grid_size = int(np.sqrt(num_patches))
        actual_patch_size = resize // grid_size
        
        print(f"[DINOv3 Process] Grid size: {grid_size}x{grid_size}")
        print(f"[DINOv3 Process] Actual patch size: {actual_patch_size}")
        
        # Create features data structure
        features_data = {
            "features": features,
            "grid_size": grid_size,
            "actual_patch_size": actual_patch_size,
            "resize": resize,
            "original_shape": img_rgb.shape,
            "processed_shape": img_resized.shape
        }
        
        # Generate positive feature images if positive points provided
        pos_feature_images = self._generate_feature_images(features_data, positive_points, "positive")
        
        # Generate negative feature images if negative points provided
        neg_feature_images = self._generate_feature_images(features_data, negative_points, "negative")
        
        # Convert processed image back to ComfyUI format (empty as requested)
        processed_tensor = torch.zeros(1, 1, 1, 3)  # Empty 1x1 image
        
        # Convert all features to visualization image
        all_features_image = self._features_to_image(features_data)
        
        return (pos_feature_images, neg_feature_images, processed_tensor, all_features_image)
    
    def _generate_feature_images(self, features_data, points, point_type):
        """Generate feature visualization images for given points"""
        if not points or not points["points"]:
            print(f"[DINOv3 Process] No {point_type} points provided, returning empty feature images")
            # Return empty image with same dimensions
            empty_image = torch.zeros(1, features_data["resize"], features_data["resize"], 3)
            return empty_image
        
        print(f"[DINOv3 Process] Generating {point_type} feature images for {len(points['points'])} points")
        
        # Generate similarity maps for all points
        feature_images = []
        for i, point in enumerate(points["points"]):
            # Both positive and negative points use the same query method
            # Convert normalized to pixel coordinates
            img_width = features_data["resize"]
            img_height = features_data["resize"]
            click_x = int(point[0] * img_width)
            click_y = int(point[1] * img_height)
            
            # Generate similarity map
            similarity_map = self._generate_similarity_map_internal(
                features_data, 
                {"x": click_x, "y": click_y}
            )
            feature_images.append(similarity_map)
        
        if feature_images:
            # Stack all feature images (if multiple)
            if len(feature_images) > 1:
                return torch.cat(feature_images, dim=0)  # Stack along batch dimension
            else:
                return feature_images[0]
        else:
            # Return empty image
            empty_image = torch.zeros(1, features_data["resize"], features_data["resize"], 3)
            return empty_image
    
    def _generate_similarity_map_internal(self, features_data, click_point):
        """Generate similarity map for clicked point (internal method)"""
        # Get feature data
        features_array = features_data["features"]
        grid_size = features_data["grid_size"]
        actual_patch_size = features_data["actual_patch_size"]
        resize = features_data["resize"]
        
        # Calculate patch coordinates
        patch_x = min(click_point['x'] // actual_patch_size, grid_size - 1)
        patch_y = min(click_point['y'] // actual_patch_size, grid_size - 1)
        patch_idx = patch_y * grid_size + patch_x
        
        print(f"[DINOv3 Process] Generating similarity for patch ({patch_y}, {patch_x}), index: {patch_idx}")
        
        # Get reference feature
        reference_feature = features_array[patch_idx]
        
        # Calculate cosine similarities
        similarities = features_array @ reference_feature / (np.linalg.norm(features_array, axis=1) * np.linalg.norm(reference_feature) + 1e-8)
        similarities = similarities.reshape(grid_size, grid_size)
        
        # Resize to image dimensions
        sim_resized = cv2.resize(similarities, (resize, resize), interpolation=cv2.INTER_CUBIC)
        sim_norm = cv2.normalize(sim_resized, None, 0, 255, cv2.NORM_MINMAX)
        sim_color = cv2.applyColorMap(sim_norm.astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        
        # Mark clicked patch
        center = ((patch_x * actual_patch_size + (patch_x + 1) * actual_patch_size) // 2,
                 (patch_y * actual_patch_size + (patch_y + 1) * actual_patch_size) // 2)
        cv2.circle(sim_color, center, radius=5, color=(0, 0, 255), thickness=-1)
        
        # Convert to RGB and then to tensor
        sim_rgb = cv2.cvtColor(sim_color, cv2.COLOR_BGR2RGB)
        sim_tensor = torch.from_numpy(sim_rgb).float() / 255.0
        sim_tensor = sim_tensor.unsqueeze(0)  # Add batch dimension
        
        return sim_tensor
    
    def _features_to_image(self, features_data):
        """Convert all features to a visualization image"""
        features_array = features_data["features"]
        grid_size = features_data["grid_size"]
        resize = features_data["resize"]
        
        # Calculate average similarity between all patch features
        # This creates a visualization showing overall feature relationships
        n_patches = features_array.shape[0]
        
        # Create a grid visualization where each patch shows its feature magnitude
        feature_magnitudes = np.linalg.norm(features_array, axis=1)
        magnitude_grid = feature_magnitudes.reshape(grid_size, grid_size)
        
        # Normalize to 0-255 range
        magnitude_norm = cv2.normalize(magnitude_grid, None, 0, 255, cv2.NORM_MINMAX)
        
        # Apply colormap for visualization
        magnitude_color = cv2.applyColorMap(magnitude_norm.astype(np.uint8), cv2.COLORMAP_JET)
        
        # Resize to image dimensions
        magnitude_resized = cv2.resize(magnitude_color, (resize, resize), interpolation=cv2.INTER_CUBIC)
        
        # Convert to RGB
        magnitude_rgb = cv2.cvtColor(magnitude_resized, cv2.COLOR_BGR2RGB)
        
        # Convert to tensor
        magnitude_tensor = torch.from_numpy(magnitude_rgb).float() / 255.0
        magnitude_tensor = magnitude_tensor.unsqueeze(0)  # Add batch dimension
        
        print(f"[DINOv3 Process] Generated all features visualization: {magnitude_tensor.shape}")
        
        return magnitude_tensor


class DINOv3PointCollector:
    """
    Interactive point collector for DINOv3 (SAM3 compatible)
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Input image to display for point selection"
                }),
                "points_store": ("STRING", {
                    "multiline": False,
                    "default": "{}",
                    "tooltip": "Internal storage for points"
                }),
                "coordinates": ("STRING", {
                    "multiline": False,
                    "default": "[]",
                    "tooltip": "Click coordinates in JSON format"
                }),
                "neg_coordinates": ("STRING", {
                    "multiline": False,
                    "default": "[]",
                    "tooltip": "Negative point coordinates in JSON format"
                }),
            }
        }
    
    RETURN_TYPES = ("SAM3_POINTS_PROMPT", "SAM3_POINTS_PROMPT")
    RETURN_NAMES = ("positive_points", "negative_points")
    FUNCTION = "collect_points"
    CATEGORY = "DINOv3"
    OUTPUT_NODE = True
    
    def collect_points(self, image, points_store, coordinates, neg_coordinates):
        print(f"[DINOv3 Point Collector] Processing points...")
        
        # Parse positive coordinates
        try:
            pos_points = json.loads(coordinates) if coordinates and coordinates.strip() else []
        except json.JSONDecodeError:
            pos_points = []
        
        # Parse negative coordinates
        try:
            neg_points = json.loads(neg_coordinates) if neg_coordinates and neg_coordinates.strip() else []
        except json.JSONDecodeError:
            neg_points = []
        
        # Get image dimensions for normalization
        img_height, img_width = image.shape[1], image.shape[2]
        print(f"[DINOv3 Point Collector] Image dimensions: {img_width}x{img_height}")
        
        # Create SAM3 compatible positive points structure
        pos_points_prompt = {
            "points": [],
            "labels": []
        }
        
        # Create SAM3 compatible negative points structure
        neg_points_prompt = {
            "points": [],
            "labels": []
        }
        
        # Convert positive points to normalized coordinates
        for point in pos_points:
            normalized_x = point['x'] / img_width
            normalized_y = point['y'] / img_height
            pos_points_prompt["points"].append([normalized_x, normalized_y])
            pos_points_prompt["labels"].append(1)  # Positive points
        
        # Convert negative points to normalized coordinates
        for point in neg_points:
            normalized_x = point['x'] / img_width
            normalized_y = point['y'] / img_height
            neg_points_prompt["points"].append([normalized_x, normalized_y])
            neg_points_prompt["labels"].append(0)  # Negative points
        
        print(f"[DINOv3 Point Collector] Collected {len(pos_points)} positive, {len(neg_points)} negative points")
        
        # Send image to frontend widget
        img_base64 = self._tensor_to_base64(image)
        
        result = {
            "ui": {"bg_image": [img_base64]},
            "result": (pos_points_prompt, neg_points_prompt)
        }
        
        return result
    
    def _generate_grid_image(self, image_tensor, features):
        """Generate image with overlay grid"""
        # Convert tensor to numpy
        img_np = (image_tensor.cpu().numpy() * 255).astype(np.uint8)
        
        # Get grid info
        grid_size = features["grid_size"]
        actual_patch_size = features["actual_patch_size"]
        resize = features["resize"]
        
        # Resize to processing size
        img_resized = cv2.resize(img_np, (resize, resize))
        
        # Draw grid
        grid_img = img_resized.copy()
        for i in range(1, grid_size):
            x = i * actual_patch_size
            cv2.line(grid_img, (x, 0), (x, resize), (255, 0, 0), 2)
        for j in range(1, grid_size):
            y = j * actual_patch_size
            cv2.line(grid_img, (0, y), (resize, y), (255, 0, 0), 2)
        
        # Convert back to tensor
        grid_tensor = torch.from_numpy(grid_img).float() / 255.0
        grid_tensor = grid_tensor.unsqueeze(0)  # Add batch dimension
        
        return grid_tensor
    
    def _generate_similarity_map(self, features, click_point, img_width, img_height):
        """Generate similarity map for clicked point"""
        # Get feature data
        features_array = features["features"]
        grid_size = features["grid_size"]
        actual_patch_size = features["actual_patch_size"]
        resize = features["resize"]
        
        # Calculate patch coordinates
        patch_x = min(click_point['x'] // actual_patch_size, grid_size - 1)
        patch_y = min(click_point['y'] // actual_patch_size, grid_size - 1)
        patch_idx = patch_y * grid_size + patch_x
        
        print(f"[DINOv3 Point Collector] Clicked patch ({patch_y}, {patch_x}), index: {patch_idx}")
        
        # Get reference feature
        reference_feature = features_array[patch_idx]
        
        # Calculate cosine similarities
        similarities = features_array @ reference_feature / (np.linalg.norm(features_array, axis=1) * np.linalg.norm(reference_feature) + 1e-8)
        similarities = similarities.reshape(grid_size, grid_size)
        
        # Resize to image dimensions
        sim_resized = cv2.resize(similarities, (resize, resize), interpolation=cv2.INTER_CUBIC)
        sim_norm = cv2.normalize(sim_resized, None, 0, 255, cv2.NORM_MINMAX)
        sim_color = cv2.applyColorMap(sim_norm.astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        
        # Mark clicked patch
        center = ((patch_x * actual_patch_size + (patch_x + 1) * actual_patch_size) // 2,
                 (patch_y * actual_patch_size + (patch_y + 1) * actual_patch_size) // 2)
        cv2.circle(sim_color, center, radius=5, color=(0, 0, 255), thickness=-1)
        
        # Convert to RGB and then to tensor
        sim_rgb = cv2.cvtColor(sim_color, cv2.COLOR_BGR2RGB)
        sim_tensor = torch.from_numpy(sim_rgb).float() / 255.0
        sim_tensor = sim_tensor.unsqueeze(0)  # Add batch dimension
        
        return sim_tensor
    
    def _tensor_to_base64(self, tensor):
        """Convert ComfyUI image tensor to base64 string for JavaScript widget"""
        # Convert from [B, H, W, C] to PIL Image
        img_array = tensor[0].cpu().numpy()
        img_array = (img_array * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_array)
        
        # Convert to base64
        buffered = io.BytesIO()
        pil_img.save(buffered, format="JPEG", quality=75)
        img_bytes = buffered.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        
        return img_base64


class DINOv3Similarity:
    """
    Generate similarity map from points and features
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "features": ("DINOV3_FEATURES", {
                    "tooltip": "DINOv3 features from DINOv3Process node"
                }),
                "points": ("SAM3_POINTS_PROMPT", {
                    "tooltip": "Points from DINOv3PointCollector or SAM3 nodes"
                }),
            }
        }
    
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("Similarity Map",)
    FUNCTION = "generate_similarity"
    CATEGORY = "DINOv3"
    
    def generate_similarity(self, features, points):
        print(f"[DINOv3 Similarity] Generating similarity map...")
        
        if not points["points"] or len(points["points"]) == 0:
            print("[DINOv3 Similarity] No points provided")
            # Return empty similarity map
            empty_map = torch.zeros(1, features["resize"], features["resize"], 3)
            return (empty_map,)
        
        # Use first point (convert from normalized to pixel coordinates)
        first_point = points["points"][0]
        img_width = features["resize"]
        img_height = features["resize"]
        
        click_x = int(first_point[0] * img_width)
        click_y = int(first_point[1] * img_height)
        
        # Generate similarity map
        similarity_map = self._generate_similarity_map_internal(
            features, 
            {"x": click_x, "y": click_y}
        )
        
        return (similarity_map,)
    
    def _generate_similarity_map_internal(self, features_data, click_point):
        """Generate similarity map for clicked point (internal method)"""
        # Get feature data
        features_array = features_data["features"]
        grid_size = features_data["grid_size"]
        actual_patch_size = features_data["actual_patch_size"]
        resize = features_data["resize"]
        
        # Calculate patch coordinates
        patch_x = min(click_point['x'] // actual_patch_size, grid_size - 1)
        patch_y = min(click_point['y'] // actual_patch_size, grid_size - 1)
        patch_idx = patch_y * grid_size + patch_x
        
        print(f"[DINOv3 Similarity] Generating similarity for patch ({patch_y}, {patch_x}), index: {patch_idx}")
        
        # Get reference feature
        reference_feature = features_array[patch_idx]
        
        # Calculate cosine similarities
        similarities = features_array @ reference_feature / (np.linalg.norm(features_array, axis=1) * np.linalg.norm(reference_feature) + 1e-8)
        similarities = similarities.reshape(grid_size, grid_size)
        
        # Resize to image dimensions
        sim_resized = cv2.resize(similarities, (resize, resize), interpolation=cv2.INTER_CUBIC)
        sim_norm = cv2.normalize(sim_resized, None, 0, 255, cv2.NORM_MINMAX)
        sim_color = cv2.applyColorMap(sim_norm.astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        
        # Mark clicked patch
        center = ((patch_x * actual_patch_size + (patch_x + 1) * actual_patch_size) // 2,
                 (patch_y * actual_patch_size + (patch_y + 1) * actual_patch_size) // 2)
        cv2.circle(sim_color, center, radius=5, color=(0, 0, 255), thickness=-1)
        
        # Convert to RGB and then to tensor
        sim_rgb = cv2.cvtColor(sim_color, cv2.COLOR_BGR2RGB)
        sim_tensor = torch.from_numpy(sim_rgb).float() / 255.0
        sim_tensor = sim_tensor.unsqueeze(0)  # Add batch dimension
        
        return sim_tensor


# Node mappings for ComfyUI registration
NODE_CLASS_MAPPINGS = {
    "DINOv3Loader": DINOv3Loader,
    "DINOv3Process": DINOv3Process,
    "DINOv3PointCollector": DINOv3PointCollector,
    "DINOv3Similarity": DINOv3Similarity,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DINOv3Loader": "DINOv3 Loader",
    "DINOv3Process": "DINOv3 Process",
    "DINOv3PointCollector": "DINOv3 Point Collector",
    "DINOv3Similarity": "DINOv3 Similarity",
}

