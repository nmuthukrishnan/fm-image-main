import os
import subprocess
from pathlib import Path
import time

# Updated base path to point to base_images directory
BASE_IMAGE_ROOT = Path('data/base_images')

def has_image_files(directory):
    """Check if directory contains image files (case-insensitive)"""
    if not directory.exists():
        return False
    
    # Support both uppercase and lowercase extensions
    extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    return any(directory.glob(ext) for ext in extensions)

def get_carts():
    """Get list of cart directories with error handling"""
    if not BASE_IMAGE_ROOT.exists():
        print(f"Error: Base directory {BASE_IMAGE_ROOT} does not exist!")
        print("Please check your path and directory structure.")
        return []
    
    carts = [d.name for d in BASE_IMAGE_ROOT.iterdir() if d.is_dir()]
    if not carts:
        print(f"No cart directories found in {BASE_IMAGE_ROOT}")
        return []
    
    print(f"Found cart types: {carts}")
    return carts

# Main execution
carts = get_carts()
if not carts:
    print("Exiting - no carts to process.")
    exit(1)

for cart in carts:
    cart_dir = BASE_IMAGE_ROOT / cart
    
    # Debug information
    print(f"\nProcessing cart: {cart}")
    print(f"Cart directory: {cart_dir}")
    
    # Check for images with improved detection
    if not has_image_files(cart_dir):
        print(f"No images found for {cart}, skipping.")
        # List what files are actually in the directory for debugging
        if cart_dir.exists():
            all_files = [f.name for f in cart_dir.iterdir() if f.is_file()]
            print(f"Files in directory: {all_files}")
        continue
    
    print(f"\n=== Draw mask for {cart} ===")
    
    # Create mask directory if it doesn't exist
    mask_dir = Path('generators/auger_cart/masks')
    mask_dir.mkdir(parents=True, exist_ok=True)
    
    mask_path = mask_dir / f'{cart}_mask.png'
    
    # Run mask visualization with error handling
    try:
        result = subprocess.run([
            'python', 
            'generators/auger_cart/visualize_mask.py', 
            cart
        ], check=True, capture_output=True, text=True)
        print("Mask creation tool launched successfully.")
    except subprocess.CalledProcessError as e:
        print(f"Error launching mask tool: {e}")
        print(f"Error output: {e.stderr}")
        continue
    except FileNotFoundError:
        print("Error: python3 not found. Try using 'python' instead.")
        continue
    
    print(f"Please finish drawing the mask for {cart} and close the window...")
    
    # Wait for mask file with timeout
    max_wait_time = 300  # 5 minutes timeout
    start_time = time.time()
    
    while not mask_path.exists():
        if time.time() - start_time > max_wait_time:
            print(f"Timeout waiting for mask file. Skipping {cart}.")
            break
        print(f"Waiting for mask file {mask_path} to be saved...")
        time.sleep(2)  # Check every 2 seconds instead of 1
    
    if not mask_path.exists():
        print(f"Mask file not created for {cart}. Skipping image generation.")
        continue
    
    print(f"\n=== Generating 20 images for {cart} ===")
    
    # Run image generation with error handling
    try:
        result = subprocess.run([
            'python', 
            'generators/auger_cart/generate_auger_cart.py', 
            '20', 
            cart
        ], check=True, capture_output=True, text=True)
        print(f"Successfully generated images for {cart}")
    except subprocess.CalledProcessError as e:
        print(f"Error generating images for {cart}: {e}")
        print(f"Error output: {e.stderr}")
        continue
    except FileNotFoundError:
        print("Error: python3 not found. Try using 'python' instead.")
        continue

print("\nAll done!")