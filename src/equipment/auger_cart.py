import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .base_equipment import BaseEquipment, BoundingBox

class AugerCart(BaseEquipment):
    """Auger cart specific implementation."""

    def _load_bounding_boxes(self) -> Dict[str, BoundingBox]:
        """Load auger cart specific bounding boxes."""
        boxes = {
            "cart1": {"left": 760, "top": 660, "right": 1440, "bottom": 1220},
            "cart2": {"left": 1420, "top": 580, "right": 2360, "bottom": 1230},
            "cart3": {"left": 1440, "top": 560, "right": 2380, "bottom": 1240},
        }
        return {name: BoundingBox(**coords) for name, coords in boxes.items()}

    def is_non_overlapping(self, new_bbox: Tuple[int, int, int, int], 
                          existing_bboxes: List[Tuple[int, int, int, int]]) -> bool:
        """Check if new bbox overlaps with existing ones."""
        for (ex1, ey1, ex2, ey2) in existing_bboxes:
            if not (new_bbox[2] <= ex1 or new_bbox[0] >= ex2 or 
                   new_bbox[3] <= ey1 or new_bbox[1] >= ey2):
                return False
        return True

    def get_valid_positions(self, 
                          bbox: BoundingBox, 
                          img_shape: Tuple[int, int], 
                          mask: Optional[np.ndarray],
                          existing_bboxes: List[Tuple[int, int, int, int]],
                          fm_size: Tuple[int, int],
                          angle: float) -> Optional[Tuple[int, int, int, int, int, int]]:
        """Get valid position for FM placement on auger cart."""
        max_attempts = 500
        half_w, half_h = fm_size[0] // 2, fm_size[1] // 2
        
        # Calculate valid range for placement
        min_x = max(bbox.left + half_w, half_w)
        max_x = min(bbox.right - half_w, img_shape[1] - half_w - 1)
        min_y = max(bbox.top + half_h, half_h)
        max_y = min(bbox.bottom - half_h, img_shape[0] - half_h - 1)
        
        if min_x > max_x or min_y > max_y:
            return None

        for _ in range(max_attempts):
            x = np.random.randint(min_x, max_x + 1)
            y = np.random.randint(min_y, max_y + 1)
            
            # Calculate rotated bbox
            rad = math.radians(angle)
            cos_a, sin_a = abs(math.cos(rad)), abs(math.sin(rad))
            rot_w = int(fm_size[0] * cos_a + fm_size[1] * sin_a)
            rot_h = int(fm_size[0] * sin_a + fm_size[1] * cos_a)
            
            x1, y1 = x - rot_w // 2, y - rot_h // 2
            x2, y2 = x1 + rot_w, y1 + rot_h
            
            if x1 < 0 or y1 < 0 or x2 > img_shape[1] or y2 > img_shape[0]:
                continue
                
            if not self.is_non_overlapping((x1, y1, x2, y2), existing_bboxes):
                continue
                
            if mask is not None:
                mask_patch = mask[max(y1,0):min(y2,mask.shape[0]), 
                                max(x1,0):min(x2,mask.shape[1])]
                if mask_patch.shape != (rot_h, rot_w):
                    continue
                if np.all(mask_patch == 255):
                    return x, y, x1, y1, x2, y2
            else:
                return x, y, x1, y1, x2, y2
                
        return None

    def process_image(self, 
                     base_img: np.ndarray, 
                     fm_img: np.ndarray, 
                     position: Tuple[int, int, int, int, int, int],
                     angle: float) -> np.ndarray:
        """Process and overlay FM image on auger cart image."""
        x, y, x1, y1, x2, y2 = position
        h, w = fm_img.shape[:2]
        
        # Rotate FM
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_fm = cv2.warpAffine(fm_img, M, (w, h), 
                                   flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=(0,0,0,0))
        
        # Ensure base image is RGBA
        if len(base_img.shape) == 3 and base_img.shape[2] == 3:
            base_rgba = cv2.cvtColor(base_img, cv2.COLOR_BGR2BGRA)
        else:
            base_rgba = base_img.copy()
        
        # Extract ROIs
        base_roi = base_rgba[y1:y2, x1:x2]
        fm_roi = rotated_fm
        
        # Skip if FM is fully transparent
        if np.all(fm_roi[:, :, 3] == 0):
            return base_rgba
        
        # Alpha blending
        alpha = fm_roi[:, :, 3:4] / 255.0
        base_roi[:, :, :3] = (1 - alpha) * base_roi[:, :, :3] + alpha * fm_roi[:, :, :3]
        base_roi[:, :, 3] = np.clip(base_roi[:, :, 3] + 
                                   fm_roi[:, :, 3] * (1 - base_roi[:, :, 3] / 255.0), 
                                   0, 255)
        
        base_rgba[y1:y2, x1:x2] = base_roi
        return base_rgba 