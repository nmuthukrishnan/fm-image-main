import os
import cv2
import numpy as np
import random
from pathlib import Path
import csv
import sys

# Directories
BASE_DIR = Path('data/base_images')
FM_DIR = Path('data/fm_images')
MASK_DIR = Path('generators/auger_cart/masks')
OUTPUT_DIR = Path('output_auger')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Parameters
MIN_FM_SIZE = (8, 8)  # Was (8, 8)
MAX_FM_SIZE = (15, 15)  # Was (15, 15)
N_IMAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 25
MIN_FM = 2
MAX_FM = 5
MASK_THRESHOLD = 127

# Accept optional cart name as second argument
cart_arg = sys.argv[2] if len(sys.argv) > 2 else None

def load_images_from_dir(directory, exts=(".png", ".jpg", ".jpeg")):
    if not directory.exists():
        return []
    return [p for p in directory.iterdir() if p.suffix.lower() in exts]

def load_mask(cart_type):
    mask_path = MASK_DIR / f"{cart_type}_mask.png"
    if not mask_path.exists():
        print(f"Warning: No mask found for {cart_type}")
        return None
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Warning: Could not load mask for {cart_type}")
        return None
    _, mask = cv2.threshold(mask, MASK_THRESHOLD, 255, cv2.THRESH_BINARY)
    return mask

def get_valid_mask_positions(mask, fm_size):
    if mask is None:
        return []
    valid_positions = np.where(mask > 0)
    if len(valid_positions[0]) == 0:
        return []
    positions = list(zip(valid_positions[1], valid_positions[0]))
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
    return cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

def random_fm_size():
    w = random.randint(MIN_FM_SIZE[0], MAX_FM_SIZE[0])
    h = random.randint(MIN_FM_SIZE[1], MAX_FM_SIZE[1])
    return (w, h)

def random_rotation_angle():
    if random.random() < 0.7:
        return random.uniform(-45, 45)
    return random.uniform(0, 360)

def random_contrast_brightness():
    contrast = random.uniform(0.8, 1.2)
    brightness = random.uniform(-10, 10)
    return contrast, brightness

def overlay_fm(base_img, fm_img, x, y, angle=0):
    fm_size = random_fm_size()
    fm_img = cv2.resize(fm_img, fm_size)
    contrast, brightness = random_contrast_brightness()
    fm_img = adjust_contrast_brightness(fm_img, contrast, brightness)
    h, w = fm_img.shape[:2]
    center = (w // 2, h // 2)
    angle = random_rotation_angle()
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    fm_img = cv2.warpAffine(fm_img, M, (w, h), 
                           flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT,
                           borderValue=(0,0,0,0))
    offset_x = random.randint(-2, 2)
    offset_y = random.randint(-2, 2)
    x1, y1 = x - w//2 + offset_x, y - h//2 + offset_y
    x2, y2 = x1 + w, y1 + h
    if x1 < 0 or y1 < 0 or x2 > base_img.shape[1] or y2 > base_img.shape[0]:
        return base_img, None
    roi = base_img[y1:y2, x1:x2].copy()
    alpha = fm_img[:, :, 3:4] / 255.0
    noise = np.random.normal(0, 0.02, alpha.shape).astype(np.float32)
    alpha = np.clip(alpha + noise, 0, 1)
    color_shift = np.random.normal(0, 5, (1, 1, 3)).astype(np.float32)
    fm_color = fm_img[:, :, :3].astype(np.float32) + color_shift
    fm_color = np.clip(fm_color, 0, 255).astype(np.uint8)
    roi[:, :, :3] = (1 - alpha) * roi[:, :, :3] + alpha * fm_color
    roi[:, :, 3] = np.clip(roi[:, :, 3] + fm_img[:, :, 3] * (1 - roi[:, :, 3] / 255.0), 0, 255)
    if random.random() < 0.3:
        kernel_size = random.choice([3, 5])
        roi = cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)
    base_img[y1:y2, x1:x2] = roi
    return base_img, (x1, y1, x2, y2)

def is_non_overlapping(new_bbox, existing_bboxes, padding=3):
    if new_bbox is None:
        return False
    x1, y1, x2, y2 = new_bbox
    for ex1, ey1, ex2, ey2 in existing_bboxes:
        if not (x2 + padding <= ex1 or x1 - padding >= ex2 or 
                y2 + padding <= ey1 or y1 - padding >= ey2):
            return False
    return True

def get_valid_position(mask, img_shape, existing_bboxes, fm_size):
    valid_positions = get_valid_mask_positions(mask, fm_size)
    if valid_positions:
        random.shuffle(valid_positions)
        for x, y in valid_positions:
            w, h = fm_size
            x1, y1 = x - w//2, y - h//2
            x2, y2 = x1 + w, y1 + h
            if is_non_overlapping((x1, y1, x2, y2), existing_bboxes):
                return x, y, x1, y1, x2, y2
    return None

def main():
    if not cart_arg:
        print("Error: Please specify a cart/location name as the second argument.")
        sys.exit(1)
    base_images = load_images_from_dir(BASE_DIR / cart_arg)
    fm_images = load_images_from_dir(FM_DIR, exts=(".png",))
    mask = load_mask(cart_arg)
    if not base_images:
        print(f"No base images found for {cart_arg}.")
        return
    if not fm_images:
        print("No FM images found in fm_images directory.")
        return
    if mask is None:
        print(f"No mask found for {cart_arg}, skipping.")
        return
    annotations = []
    for idx in range(N_IMAGES):
        base_path = random.choice(base_images)
        base_img = cv2.imread(str(base_path), cv2.IMREAD_UNCHANGED)
        if base_img is None:
            continue
        if len(base_img.shape) == 3 and base_img.shape[2] == 3:
            base_img = cv2.cvtColor(base_img, cv2.COLOR_BGR2BGRA)
        n_fms = random.randint(MIN_FM, MAX_FM)
        used_bboxes = []
        fm_annots = []
        for _ in range(n_fms):
            fm_path = random.choice(fm_images)
            fm_img = cv2.imread(str(fm_path), cv2.IMREAD_UNCHANGED)
            if fm_img is None:
                print(f"Warning: Could not read FM image {fm_path}")
                continue
            if fm_img.shape[2] != 4:
                print(f"Warning: FM image {fm_path.name} does not have alpha channel (RGBA). Skipping.")
                continue
            fm_size = random_fm_size()
            pos = get_valid_position(mask, base_img.shape[:2], used_bboxes, fm_size)
            if pos is None:
                print(f"Warning: No valid position for FM object of size {fm_size}")
                continue
            x, y, x1, y1, x2, y2 = pos
            base_img, actual_bbox = overlay_fm(base_img, fm_img, x, y)
            if actual_bbox is not None:
                used_bboxes.append(actual_bbox)
                actual_x1, actual_y1, actual_x2, actual_y2 = actual_bbox
                fm_annots.append({
                    'filename': f'{cart_arg}_{idx:03d}.png',
                    'cart_type': cart_arg,
                    'fm_image': fm_path.name,
                    'x': (actual_x1 + actual_x2) // 2,
                    'y': (actual_y1 + actual_y2) // 2,
                    'width': actual_x2 - actual_x1,
                    'height': actual_y2 - actual_y1,
                    'angle': round(random_rotation_angle(), 2)
                })
        if fm_annots:
            out_path = OUTPUT_DIR / f'{cart_arg}_{idx:03d}.png'
            cv2.imwrite(str(out_path), base_img)
            annotations.extend(fm_annots)
            print(f"Generated {out_path.name} with {len(fm_annots)} FMs")
        else:
            print(f"Skipped {cart_arg}_{idx:03d}.png: No FM objects placed.")
    if annotations:
        with open(OUTPUT_DIR / f'{cart_arg}_annotations.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['filename', 'cart_type', 'fm_image', 
                                                 'x', 'y', 'width', 'height', 'angle'])
            writer.writeheader()
            writer.writerows(annotations)
        print(f"\nGenerated {len(annotations)} total FMs for {cart_arg}")
        print(f"Results saved in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()