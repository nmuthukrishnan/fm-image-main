import os
import cv2
import numpy as np
import random
from pathlib import Path
import csv

# Directories
BASE_DIR = Path('data/surge')
FM_DIR = Path('../../data/fm_images')  # Use the global fm_images directory
MASK_DIR = Path('masks')
OUTPUT_DIR = Path('output')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Parameters
MIN_FM_SIZE = (8, 8)    # Minimum size of FM overlays
MAX_FM_SIZE = (15, 15)  # Maximum size of FM overlays
N_IMAGES = 40          # Number of images to generate
MIN_FM = 2            # Min FMs per image
MAX_FM = 5            # Max FMs per image
MASK_THRESHOLD = 127  # Threshold for mask binary conversion

# Bounding box for surge loader (used as fallback if mask is invalid)
BOUNDING_BOX = {
    "left": 760,    # Adjust these values based on surge loader dimensions
    "top": 660,     # Adjust these values based on surge loader dimensions
    "right": 1440,  # Adjust these values based on surge loader dimensions
    "bottom": 1220  # Adjust these values based on surge loader dimensions
}

def load_images_from_dir(directory, exts=(".png", ".jpg", ".jpeg")):
    """Load all images with given extensions from directory."""
    if not directory.exists():
        return []
    return [p for p in directory.iterdir() if p.suffix.lower() in exts]

def load_mask():
    """Load and validate mask for surge loader."""
    mask_path = MASK_DIR / "surge_loader_mask.png"
    if not mask_path.exists():
        print(f"Warning: No mask found for surge loader")
        return None
    
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Warning: Could not load mask for surge loader")
        return None
    
    # Convert to binary mask
    _, mask = cv2.threshold(mask, MASK_THRESHOLD, 255, cv2.THRESH_BINARY)
    return mask

def get_valid_mask_positions(mask, fm_size):
    """Get list of valid positions from mask where FM can be placed."""
    if mask is None:
        return []
    
    # Find all white pixels in mask
    valid_positions = np.where(mask > 0)
    if len(valid_positions[0]) == 0:
        return []
    
    # Convert to list of (x, y) coordinates
    positions = list(zip(valid_positions[1], valid_positions[0]))  # Note: x,y swap due to numpy's row,col format
    
    # Filter positions that would fit FM
    w, h = fm_size
    valid_positions = []
    for x, y in positions:
        x1, y1 = x - w//2, y - h//2
        x2, y2 = x1 + w, y1 + h
        if (x1 >= 0 and y1 >= 0 and 
            x2 < mask.shape[1] and y2 < mask.shape[0] and
            np.all(mask[y1:y2, x1:x2] > 0)):
            valid_positions.append((x, y))
    
    return valid_positions

def adjust_contrast_brightness(img, contrast=1.0, brightness=0):
    """Adjust contrast and brightness of an image."""
    return cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

def random_fm_size():
    """Generate random FM size within bounds."""
    w = random.randint(MIN_FM_SIZE[0], MAX_FM_SIZE[0])
    h = random.randint(MIN_FM_SIZE[1], MAX_FM_SIZE[1])
    return (w, h)

def random_rotation_angle():
    """Generate random rotation angle with bias towards certain angles."""
    # 70% chance of angles between -45 and 45 degrees
    if random.random() < 0.7:
        return random.uniform(-45, 45)
    # 30% chance of any angle
    return random.uniform(0, 360)

def random_contrast_brightness():
    """Generate random contrast and brightness adjustments."""
    # Contrast: 0.8 to 1.2 (subtle variations)
    contrast = random.uniform(0.8, 1.2)
    # Brightness: -10 to 10 (subtle variations)
    brightness = random.uniform(-10, 10)
    return contrast, brightness

def augment_fm_image(fm_img):
    """Apply random augmentations to FM image for realism."""
    # Random horizontal flip
    if random.random() < 0.5:
        fm_img = cv2.flip(fm_img, 1)
    # Random vertical flip
    if random.random() < 0.2:
        fm_img = cv2.flip(fm_img, 0)
    # Random crop (cut by half or random fraction)
    h, w = fm_img.shape[:2]
    crop_type = random.choice(['none', 'left', 'right', 'top', 'bottom'])
    if crop_type == 'left':
        fm_img[:, :w//2] = 0
    elif crop_type == 'right':
        fm_img[:, w//2:] = 0
    elif crop_type == 'top':
        fm_img[:h//2, :] = 0
    elif crop_type == 'bottom':
        fm_img[h//2:, :] = 0
    # You can add more augmentations here if desired
    return fm_img

def overlay_fm(base_img, fm_img, x, y, angle=0):
    """Overlay FM image onto base image with optional rotation and adjustments."""
    # Randomly adjust FM size
    fm_size = random_fm_size()
    fm_img = cv2.resize(fm_img, fm_size)
    # Augment FM image for realism
    fm_img = augment_fm_image(fm_img)
    
    # Apply random contrast and brightness
    contrast, brightness = random_contrast_brightness()
    fm_img = adjust_contrast_brightness(fm_img, contrast, brightness)
    
    # Rotate FM
    h, w = fm_img.shape[:2]
    center = (w // 2, h // 2)
    angle = random_rotation_angle()
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    fm_img = cv2.warpAffine(fm_img, M, (w, h), 
                           flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT,
                           borderValue=(0,0,0,0))
    
    # Calculate overlay position with slight random offset
    offset_x = random.randint(-2, 2)
    offset_y = random.randint(-2, 2)
    x1, y1 = x - w//2 + offset_x, y - h//2 + offset_y
    x2, y2 = x1 + w, y1 + h
    
    # Check bounds
    if x1 < 0 or y1 < 0 or x2 > base_img.shape[1] or y2 > base_img.shape[0]:
        return base_img, None
    
    # Extract ROIs
    roi = base_img[y1:y2, x1:x2].copy()
    
    # Enhanced alpha blending with slight noise
    alpha = fm_img[:, :, 3:4] / 255.0
    # Add slight noise to alpha channel
    noise = np.random.normal(0, 0.02, alpha.shape).astype(np.float32)
    alpha = np.clip(alpha + noise, 0, 1)
    
    # Blend with slight color variation
    color_shift = np.random.normal(0, 5, (1, 1, 3)).astype(np.float32)
    fm_color = fm_img[:, :, :3].astype(np.float32) + color_shift
    fm_color = np.clip(fm_color, 0, 255).astype(np.uint8)
    
    roi[:, :, :3] = (1 - alpha) * roi[:, :, :3] + alpha * fm_color
    roi[:, :, 3] = np.clip(roi[:, :, 3] + fm_img[:, :, 3] * (1 - roi[:, :, 3] / 255.0), 0, 255)
    
    # Apply slight blur to edges for more natural look
    if random.random() < 0.3:  # 30% chance of edge blur
        kernel_size = random.choice([3, 5])
        roi = cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)
    
    base_img[y1:y2, x1:x2] = roi
    return base_img, (x1, y1, x2, y2)

def is_non_overlapping(new_bbox, existing_bboxes, padding=3):
    """Check if new bbox overlaps with existing bboxes."""
    if new_bbox is None:
        return False
    x1, y1, x2, y2 = new_bbox
    for ex1, ey1, ex2, ey2 in existing_bboxes:
        if not (x2 + padding <= ex1 or x1 - padding >= ex2 or 
                y2 + padding <= ey1 or y1 - padding >= ey2):
            return False
    return True

def get_valid_position(mask, bbox, img_shape, existing_bboxes, fm_size):
    """Find a valid, non-overlapping position for FM using mask."""
    if mask is not None:
        valid_positions = get_valid_mask_positions(mask, fm_size)
        if valid_positions:
            # Try positions from mask first
            random.shuffle(valid_positions)
            for x, y in valid_positions:
                w, h = fm_size
                x1, y1 = x - w//2, y - h//2
                x2, y2 = x1 + w, y1 + h
                if is_non_overlapping((x1, y1, x2, y2), existing_bboxes):
                    return x, y, x1, y1, x2, y2
    
    # Fallback to bounding box if mask is invalid or no valid positions found
    max_attempts = 100
    for _ in range(max_attempts):
        x = random.randint(bbox['left'], bbox['right'])
        y = random.randint(bbox['top'], bbox['bottom'])
        w, h = fm_size
        x1, y1 = x - w//2, y - h//2
        x2, y2 = x1 + w, y1 + h
        
        if (x1 >= 0 and y1 >= 0 and 
            x2 <= img_shape[1] and y2 <= img_shape[0] and
            is_non_overlapping((x1, y1, x2, y2), existing_bboxes)):
            return x, y, x1, y1, x2, y2
    return None

def main():
    # Load images
    base_images = load_images_from_dir(BASE_DIR)
    fm_images = load_images_from_dir(FM_DIR, exts=(".png",))
    
    # Load mask
    mask = load_mask()
    
    # Validate inputs
    if not base_images:
        print("No base images found.")
        return
    if not fm_images:
        print("No FM images found in fm_images directory.")
        return
    
    annotations = []
    
    # Generate images
    for idx in range(N_IMAGES):
        # Load and prepare base image
        base_path = random.choice(base_images)
        base_img = cv2.imread(str(base_path), cv2.IMREAD_UNCHANGED)
        if base_img is None:
            continue
        if len(base_img.shape) == 3 and base_img.shape[2] == 3:
            base_img = cv2.cvtColor(base_img, cv2.COLOR_BGR2BGRA)
        
        # Generate FMs for this image
        n_fms = random.randint(MIN_FM, MAX_FM)
        used_bboxes = []
        fm_annots = []
        
        for _ in range(n_fms):
            # Load and prepare FM
            fm_path = random.choice(fm_images)
            fm_img = cv2.imread(str(fm_path), cv2.IMREAD_UNCHANGED)
            if fm_img is None or fm_img.shape[2] != 4:
                continue
            
            # Get valid position using mask
            fm_size = random_fm_size()
            pos = get_valid_position(mask, BOUNDING_BOX, base_img.shape[:2], used_bboxes, fm_size)
            if pos is None:
                continue
                
            x, y, x1, y1, x2, y2 = pos
            
            # Overlay FM with rotation and adjustments
            base_img, actual_bbox = overlay_fm(base_img, fm_img, x, y)
            if actual_bbox is not None:
                used_bboxes.append(actual_bbox)
                
                # Record annotation with actual size and position
                actual_x1, actual_y1, actual_x2, actual_y2 = actual_bbox
                fm_annots.append({
                    'filename': f'surge_loader_{idx:03d}.png',
                    'fm_image': fm_path.name,
                    'x': (actual_x1 + actual_x2) // 2,
                    'y': (actual_y1 + actual_y2) // 2,
                    'width': actual_x2 - actual_x1,
                    'height': actual_y2 - actual_y1,
                    'angle': round(random_rotation_angle(), 2)
                })
        
        if fm_annots:
            # Save image
            out_path = OUTPUT_DIR / f'surge_loader_{idx:03d}.png'
            cv2.imwrite(str(out_path), base_img)
            annotations.extend(fm_annots)
            print(f"Generated {out_path.name} with {len(fm_annots)} FMs")
    
    # Save annotations
    if annotations:
        with open(OUTPUT_DIR / 'annotations.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['filename', 'fm_image', 
                                                 'x', 'y', 'width', 'height', 'angle'])
            writer.writeheader()
            writer.writerows(annotations)
        print(f"\nGenerated {len(annotations)} total FMs across all images")
        print(f"Results saved in {OUTPUT_DIR}")

if __name__ == "__main__":
    main() 