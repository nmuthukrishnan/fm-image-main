import subprocess
from pathlib import Path

BASE_IMAGE_ROOT = Path('data/base_images')
carts = [d.name for d in BASE_IMAGE_ROOT.iterdir() if d.is_dir()]

for cart in carts:
    cart_dir = BASE_IMAGE_ROOT / cart
    if not any(cart_dir.glob('*.[pj][np]g')):
        print(f"No images found for {cart}, skipping.")
        continue
    print(f"\n=== Generating 20 images for {cart} ===")
    subprocess.run(['python3', 'generators/auger_cart/generate_auger_cart.py', '20', cart])
print("\nAll done!") 