#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import cv2
import numpy as np
from pathlib import Path

from config.equipment_config import get_equipment_config, get_available_equipment_types

def create_mask(equipment_type: str, output_dir: Path) -> None:
    """Create mask images for specified equipment type."""
    config = get_equipment_config(equipment_type)
    mask_settings = config["mask_settings"]
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get image size and ellipses from config
    img_shape = mask_settings["image_size"]
    ellipses = mask_settings["ellipses"]
    
    # Create mask for each section
    if equipment_type == "surge_loader":
        # Only create the left_meat mask
        ellipses = {k: v for k, v in ellipses.items() if k == "left_meat"}

    for section_name, (cx, cy, ax, ay, angle) in ellipses.items():
        # Create blank mask
        mask = np.zeros(img_shape, dtype=np.uint8)
        
        # Draw ellipse
        cv2.ellipse(mask, (cx, cy), (ax, ay), angle, 0, 360, 255, -1)
        
        # Save mask
        output_path = output_dir / f"{section_name}_mask.png"
        cv2.imwrite(str(output_path), mask)
        print(f"Created mask for {section_name} at {output_path}")

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Create mask images for equipment")
    parser.add_argument("--equipment", type=str, required=True,
                       choices=get_available_equipment_types(),
                       help="Type of equipment to create masks for")
    parser.add_argument("--output-dir", type=str, default="data/masks",
                       help="Directory to save mask images")
    
    args = parser.parse_args()
    
    try:
        create_mask(args.equipment, Path(args.output_dir))
        print("Mask creation completed successfully")
    except Exception as e:
        print(f"Mask creation failed: {str(e)}")
        raise

if __name__ == "__main__":
    main() 