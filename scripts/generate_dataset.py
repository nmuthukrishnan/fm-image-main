#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import csv
import logging
import random
from pathlib import Path
from typing import List, Dict

import cv2
import numpy as np

from src.equipment.auger_cart import AugerCart
from src.equipment.surge_loader import SurgeLoader
from config.equipment_config import get_equipment_config, get_available_equipment_types

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DatasetGenerator:
    """Handles the generation of synthetic dataset with FM overlays."""

    def __init__(self, equipment_type: str, base_dir: str, fm_dir: str, 
                 output_dir: str, mask_dir: str = "masks"):
        """Initialize the dataset generator."""
        self.config = get_equipment_config(equipment_type)
        self.equipment = self._create_equipment(equipment_type)
        
        self.base_dir = Path(base_dir)
        self.fm_dir = Path(fm_dir)
        self.output_dir = Path(output_dir)
        self.mask_dir = Path(mask_dir)
        
        self.fm_images: List[Path] = []
        self.setup_directories()
        self.load_fm_images()
        self.equipment.load_masks(self.mask_dir)

    def _create_equipment(self, equipment_type: str):
        """Create equipment instance based on type."""
        if equipment_type == "auger_cart":
            return AugerCart(equipment_type, self.config)
        elif equipment_type == "surge_loader":
            return SurgeLoader(equipment_type, self.config)
        raise ValueError(f"Unsupported equipment type: {equipment_type}")

    def setup_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for bbox_name in self.equipment.bounding_box_names:
            (self.base_dir / bbox_name).mkdir(parents=True, exist_ok=True)

    def load_fm_images(self) -> None:
        """Load all valid FM images from the FM directory."""
        self.fm_images = []
        for ext in self.config["image_extensions"]:
            for img_path in self.fm_dir.glob(f"*{ext}"):
                img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
                if img is not None and len(img.shape) >= 3:
                    if img.shape[2] == 3:  # Convert RGB to RGBA
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
                    self.fm_images.append(img_path)
        
        if not self.fm_images:
            raise ValueError("No valid FM images found in the FM directory")

    def get_next_index(self, bbox_name: str) -> int:
        """Find the next available index for output files."""
        pattern = f"{bbox_name}_(\d+).png"
        max_idx = -1
        for f in self.output_dir.glob(f"{bbox_name}_*.png"):
            try:
                idx = int(f.stem.split('_')[1])
                max_idx = max(max_idx, idx)
            except (ValueError, IndexError):
                continue
        return max_idx + 1

    def generate_dataset(self, n_per_section: int = 20, append: bool = True) -> None:
        """Generate synthetic dataset."""
        annotations = []
        
        for bbox_name in self.equipment.bounding_box_names:
            section_dir = self.base_dir / bbox_name
            base_images = []
            
            # Find base images
            for ext in self.config["image_extensions"]:
                base_images.extend(list(section_dir.glob(f"*{ext}")))
            
            if not base_images:
                logger.warning(f"No base images found for {bbox_name}")
                continue
            
            # Get mask for this section
            mask = self.equipment.get_mask(bbox_name)
            start_idx = self.get_next_index(bbox_name)
            
            # Get section-specific settings if available
            if hasattr(self.equipment, 'get_section_config'):
                section_config = self.equipment.get_section_config(bbox_name)
                min_fm_count = section_config["min_fm_count"]
                max_fm_count = section_config["max_fm_count"]
                fm_size = section_config["fm_size"]
            else:
                min_fm_count = self.config["min_fm_count"]
                max_fm_count = self.config["max_fm_count"]
                fm_size = self.config["fm_size"]
            
            # Generate images
            for idx in range(start_idx, start_idx + n_per_section):
                base_path = random.choice(base_images)
                base_img = cv2.imread(str(base_path), cv2.IMREAD_UNCHANGED)
                if base_img is None:
                    continue
                
                bbox = self.equipment.bounding_boxes[bbox_name]
                img_shape = base_img.shape[:2]
                
                # Determine number of FMs to add
                n_fms = random.randint(min_fm_count, max_fm_count)
                
                used_bboxes = []
                output_img = base_img.copy()
                fm_annots = []
                
                # Add FMs
                for _ in range(n_fms):
                    fm_path = random.choice(self.fm_images)
                    fm_img = cv2.imread(str(fm_path), cv2.IMREAD_UNCHANGED)
                    if fm_img is None:
                        continue
                    
                    # Resize FM
                    fm_img = cv2.resize(fm_img, fm_size)
                    
                    # Random angle
                    angle = random.uniform(
                        self.config["min_angle"],
                        self.config["max_angle"]
                    )
                    
                    # Get valid position
                    pos = self.equipment.get_valid_positions(
                        bbox, img_shape, mask, used_bboxes,
                        fm_size, angle
                    )
                    
                    if pos is None:
                        continue
                    
                    # Process image
                    output_img = self.equipment.process_image(
                        output_img, fm_img, pos, angle
                    )
                    
                    x, y, x1, y1, x2, y2 = pos
                    used_bboxes.append((x1, y1, x2, y2))
                    
                    # Add annotation
                    fm_annots.append({
                        "filename": f"{bbox_name}_{idx:03d}.png",
                        "section": bbox_name,
                        "fm_image": fm_path.name,
                        "x": x,
                        "y": y,
                        "width": x2 - x1,
                        "height": y2 - y1,
                        "angle": round(angle, 2)
                    })
                
                if fm_annots:
                    # Save image
                    output_filename = f"{bbox_name}_{idx:03d}.png"
                    output_path = self.output_dir / output_filename
                    cv2.imwrite(str(output_path), output_img)
                    
                    # Add annotations
                    annotations.extend(fm_annots)
                    logger.info(f"Saved {output_filename} with {len(fm_annots)} FMs")
        
        # Save annotations
        self.save_annotations(annotations, append=append)

    def save_annotations(self, annotations: List[Dict], append: bool = False) -> None:
        """Save annotations to CSV file."""
        csv_path = self.output_dir / "annotations.csv"
        fieldnames = ["filename", "section", "fm_image", "x", "y", 
                     "width", "height", "angle"]
        
        mode = 'a' if append and csv_path.exists() else 'w'
        write_header = not (append and csv_path.exists())
        
        with open(csv_path, mode, newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(annotations)

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Generate synthetic dataset with FM overlays")
    parser.add_argument("--equipment", type=str, required=True,
                       choices=get_available_equipment_types(),
                       help="Type of equipment to generate dataset for")
    parser.add_argument("--count", type=int, default=20,
                       help="Number of images to generate per section")
    parser.add_argument("--base-dir", type=str, default="data/base_images",
                       help="Directory containing base images")
    parser.add_argument("--fm-dir", type=str, default="data/fm_images",
                       help="Directory containing FM images")
    parser.add_argument("--output-dir", type=str, default="output",
                       help="Directory to save generated images")
    parser.add_argument("--mask-dir", type=str, default="data/masks",
                       help="Directory containing mask images")
    parser.add_argument("--append", action="store_true",
                       help="Append to existing dataset")
    
    args = parser.parse_args()
    
    try:
        generator = DatasetGenerator(
            equipment_type=args.equipment,
            base_dir=args.base_dir,
            fm_dir=args.fm_dir,
            output_dir=args.output_dir,
            mask_dir=args.mask_dir
        )
        generator.generate_dataset(n_per_section=args.count, append=args.append)
        logger.info("Dataset generation completed successfully")
    except Exception as e:
        logger.error(f"Dataset generation failed: {str(e)}")
        raise

if __name__ == "__main__":
    main() 