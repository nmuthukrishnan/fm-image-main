from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2

@dataclass
class BoundingBox:
    """Represents a bounding box with validation."""
    left: int
    top: int
    right: int
    bottom: int

    def __post_init__(self):
        """Validate bounding box coordinates."""
        if not (self.left < self.right and self.top < self.bottom):
            raise ValueError("Invalid bounding box coordinates")
        if any(x < 0 for x in [self.left, self.top, self.right, self.bottom]):
            raise ValueError("Bounding box coordinates cannot be negative")

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def contains_point(self, x: int, y: int, padding: Tuple[int, int] = (0, 0)) -> bool:
        """Check if a point (with padding) is within the bounding box."""
        pad_x, pad_y = padding
        return (self.left + pad_x <= x <= self.right - pad_x and
                self.top + pad_y <= y <= self.bottom - pad_y)

class BaseEquipment(ABC):
    """Base class for all equipment types."""

    def __init__(self, name: str, config: Dict):
        """Initialize equipment with name and configuration."""
        self.name = name
        self.config = config
        self.bounding_boxes = self._load_bounding_boxes()
        self.masks = {}

    @abstractmethod
    def _load_bounding_boxes(self) -> Dict[str, BoundingBox]:
        """Load equipment-specific bounding boxes."""
        pass

    @abstractmethod
    def get_valid_positions(self, 
                          bbox: BoundingBox, 
                          img_shape: Tuple[int, int], 
                          mask: Optional[np.ndarray],
                          existing_bboxes: List[Tuple[int, int, int, int]],
                          fm_size: Tuple[int, int],
                          angle: float) -> Optional[Tuple[int, int, int, int, int, int]]:
        """Get valid positions for FM placement."""
        pass

    @abstractmethod
    def process_image(self, 
                     base_img: np.ndarray, 
                     fm_img: np.ndarray, 
                     position: Tuple[int, int, int, int, int, int],
                     angle: float) -> np.ndarray:
        """Process and overlay FM image on base image."""
        pass

    def load_masks(self, mask_dir: Path) -> None:
        """Load equipment-specific masks."""
        for mask_name in self.bounding_boxes.keys():
            mask_path = mask_dir / f"{mask_name}_mask.png"
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    self.masks[mask_name] = mask

    def get_mask(self, mask_name: str) -> Optional[np.ndarray]:
        """Get mask for specific part of equipment."""
        return self.masks.get(mask_name)

    @property
    def equipment_type(self) -> str:
        """Get equipment type name."""
        return self.name

    @property
    def bounding_box_names(self) -> List[str]:
        """Get list of bounding box names."""
        return list(self.bounding_boxes.keys()) 