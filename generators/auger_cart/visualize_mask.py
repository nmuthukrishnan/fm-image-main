import cv2
import numpy as np
import sys
from pathlib import Path

# Usage: python visualize_mask.py cart1

CART = sys.argv[1] if len(sys.argv) > 1 else 'cart1'
BASE_IMAGE_DIR = Path('data/base_images') / CART
MASK_PATH = Path('generators/auger_cart/masks') / f'{CART}_mask.png'

# Find a base image (case-insensitive)
base_images = (list(BASE_IMAGE_DIR.glob('*.png')) + list(BASE_IMAGE_DIR.glob('*.PNG')) +
               list(BASE_IMAGE_DIR.glob('*.jpg')) + list(BASE_IMAGE_DIR.glob('*.JPG')) +
               list(BASE_IMAGE_DIR.glob('*.jpeg')) + list(BASE_IMAGE_DIR.glob('*.JPEG')))

if not base_images:
    print(f'No base images found for {CART} in {BASE_IMAGE_DIR}')
    sys.exit(1)

base_img = cv2.imread(str(base_images[0]))
if base_img is None:
    print(f'Could not read base image: {base_images[0]}')
    sys.exit(1)

print(f'Using base image: {base_images[0]}')

# Initialize mask
mask_dir = Path('generators/auger_cart/masks')
mask_dir.mkdir(parents=True, exist_ok=True)

# Start with empty mask
mask_save = np.zeros(base_img.shape[:2], dtype=np.uint8)
freehand_img = base_img.copy()

# Drawing variables
drawing = False
contour_points = []

def freehand_draw(event, x, y, flags, param):
    global drawing, contour_points, freehand_img, mask_save
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        contour_points = [(x, y)]
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            contour_points.append((x, y))
            temp = freehand_img.copy()
            if len(contour_points) > 1:
                cv2.polylines(temp, [np.array(contour_points)], False, (0, 255, 255), 2)
            cv2.imshow(f'Mask overlay for {CART}', temp)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        if len(contour_points) > 2:
            cv2.fillPoly(freehand_img, [np.array(contour_points)], (0, 255, 255))
            cv2.fillPoly(mask_save, [np.array(contour_points)], 255)
            cv2.imshow(f'Mask overlay for {CART}', freehand_img)
            print(f'Freehand contour drawn with {len(contour_points)} points')
            
            # Save the mask
            mask_path = mask_dir / f'{CART}_mask.png'
            cv2.imwrite(str(mask_path), mask_save)
            print(f'Saved binary mask to {mask_path}')
        else:
            print('Contour too small, not drawn.')

print(f"Draw valid areas for {CART}. Press 'q' to quit and save. Press 's' to save mask at any time.")
cv2.namedWindow(f'Mask overlay for {CART}')
cv2.setMouseCallback(f'Mask overlay for {CART}', freehand_draw)
cv2.imshow(f'Mask overlay for {CART}', freehand_img)

while True:
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # Save the mask when 's' is pressed
        mask_path = mask_dir / f'{CART}_mask.png'
        cv2.imwrite(str(mask_path), mask_save)
        print(f"Mask saved to {mask_path} (via 's' key)")

cv2.destroyAllWindows()

# Final save
if mask_save.any():  # If mask has any drawn areas
    final_mask_path = mask_dir / f'{CART}_mask.png'
    cv2.imwrite(str(final_mask_path), mask_save)
    print(f'Final mask saved to {final_mask_path}')
else:
    print('No mask areas drawn.')
