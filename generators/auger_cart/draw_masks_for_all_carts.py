import cv2
import numpy as np
from pathlib import Path

BASE_IMAGE_ROOT = Path('data/base_images')
MASK_DIR = Path('generators/auger_cart/masks')
MASK_DIR.mkdir(parents=True, exist_ok=True)

carts = [d.name for d in BASE_IMAGE_ROOT.iterdir() if d.is_dir()]

for cart in carts:
    cart_dir = BASE_IMAGE_ROOT / cart
    images = list(cart_dir.glob('*.png')) + list(cart_dir.glob('*.jpg')) + list(cart_dir.glob('*.jpeg'))
    if not images:
        print(f'No images found for {cart}, skipping.')
        continue
    img = cv2.imread(str(images[0]))
    if img is None:
        print(f'Could not read image for {cart}, skipping.')
        continue
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    state = {'drawing': False, 'contour_points': [], 'display_img': img.copy(), 'mask': mask}
    print(f'\nDraw freehand mask for: {cart}')
    print('Draw with left mouse button. Press Enter or Space to save and move to next cart.')

    def freehand_draw(event, x, y, flags, param):
        s = param
        if event == cv2.EVENT_LBUTTONDOWN:
            s['drawing'] = True
            s['contour_points'] = [(x, y)]
        elif event == cv2.EVENT_MOUSEMOVE:
            if s['drawing']:
                s['contour_points'].append((x, y))
                temp = s['display_img'].copy()
                if len(s['contour_points']) > 1:
                    cv2.polylines(temp, [np.array(s['contour_points'])], False, (0, 255, 255), 2)
                cv2.imshow(f'Mask for {cart}', temp)
        elif event == cv2.EVENT_LBUTTONUP:
            s['drawing'] = False
            if len(s['contour_points']) > 2:
                cv2.fillPoly(s['display_img'], [np.array(s['contour_points'])], (0, 255, 255))
                cv2.fillPoly(s['mask'], [np.array(s['contour_points'])], 255)
                cv2.imshow(f'Mask for {cart}', s['display_img'])
            else:
                print('Contour too small, not drawn.')

    cv2.namedWindow(f'Mask for {cart}')
    cv2.setMouseCallback(f'Mask for {cart}', freehand_draw, state)
    cv2.imshow(f'Mask for {cart}', state['display_img'])
    while True:
        key = cv2.waitKey(0)
        if key in [13, 32]:  # Enter or Space
            break
    cv2.destroyAllWindows()
    mask_path = MASK_DIR / f'{cart}_mask.png'
    cv2.imwrite(str(mask_path), state['mask'])
    print(f'Saved mask for {cart} to {mask_path}')

print('\nAll masks drawn and saved!') 