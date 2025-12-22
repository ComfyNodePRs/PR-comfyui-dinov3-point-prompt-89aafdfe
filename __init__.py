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

# Only run initialization and imports when loaded by ComfyUI
import os
import sys
import traceback

# Version info
__version__ = "1.0.0"

# Track initialization status
INIT_SUCCESS = False
INIT_ERRORS = []

# Detect if running under pytest
force_init = os.environ.get('DINOV3_FORCE_INIT') == '1'
is_pytest = 'PYTEST_CURRENT_TEST' in os.environ
skip_init = is_pytest and not force_init

if not skip_init:
    print(f"[DINOv3] DINOv3 ComfyUI Plugin v{__version__} initializing...")

    # Step 1: Register DINOv3 model folder with ComfyUI
    try:
        import folder_paths
        dinov3_model_dir = os.path.join(folder_paths.models_dir, "dinov3")
        os.makedirs(dinov3_model_dir, exist_ok=True)
        folder_paths.add_model_folder_path("dinov3", dinov3_model_dir)
        print(f"[DINOv3] [OK] Registered model folder: {dinov3_model_dir}")
    except Exception as e:
        error_msg = f"Failed to register model folder: {str(e)}"
        INIT_ERRORS.append(error_msg)
        print(f"[DINOv3] [WARNING] {error_msg}")

    # Step 2: Import node classes
    try:
        from .dinov3_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
        print("[DINOv3] [OK] Node classes imported successfully")
        print(f"[DINOv3] Available nodes: {', '.join(NODE_CLASS_MAPPINGS.keys())}")
        INIT_SUCCESS = True
    except Exception as e:
        error_msg = f"Failed to import node classes: {str(e)}"
        INIT_ERRORS.append(error_msg)
        print(f"[DINOv3] [WARNING] {error_msg}")
        print(f"[DINOv3] Traceback:\n{traceback.format_exc()}")

        # Set empty mappings if import failed
        NODE_CLASS_MAPPINGS = {}
        NODE_DISPLAY_NAME_MAPPINGS = {}

    # Report final status
    if INIT_SUCCESS:
        print(f"[DINOv3] [OK] Loaded successfully!")
    else:
        print(f"[DINOv3] [ERROR] Failed to load ({len(INIT_ERRORS)} error(s)):")
        for error in INIT_ERRORS:
            print(f"  - {error}")
        print("[DINOv3] Please check errors above and your installation.")

else:
    # During testing, skip initialization to prevent import errors
    print(f"[DINOv3] DINOv3 ComfyUI Plugin v{__version__} running in pytest mode - skipping initialization")
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

# Web directory for custom UI
WEB_DIRECTORY = "./web"

# Export for ComfyUI
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']
