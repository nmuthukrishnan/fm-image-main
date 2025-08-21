import cv2
import numpy as np
from pathlib import Path

def create_mask(image_path, output_path):
    """Create a mask for the meat cone in the surge loader image."""
    # Read the image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return
    
    # Create a window and set mouse callback
    window_name = "Create Mask (Press 'q' to quit, 's' to save)"
    cv2.namedWindow(window_name)
    
    # Initialize mask
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    drawing = False
    points = []
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal drawing, points, mask
        
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            points = [(x, y)]
            # Start new mask
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
            
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            points.append((x, y))
            # Draw line on mask
            if len(points) > 1:
                cv2.line(mask, points[-2], points[-1], 255, 2)
                
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            if len(points) > 2:
                # Close the polygon
                cv2.line(mask, points[-1], points[0], 255, 2)
                # Fill the polygon
                cv2.fillPoly(mask, [np.array(points)], 255)
    
    cv2.setMouseCallback(window_name, mouse_callback)
    
    while True:
        # Create display image
        display = img.copy()
        # Overlay mask in red
        display[mask > 0] = display[mask > 0] * 0.5 + np.array([0, 0, 255], dtype=np.uint8) * 0.5
        
        cv2.imshow(window_name, display)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):  # Quit
            break
        elif key == ord('s'):  # Save
            # Ensure output directory exists
            output_path.parent.mkdir(parents=True, exist_ok=True)
            # Save mask
            cv2.imwrite(str(output_path), mask)
            print(f"Mask saved to {output_path}")
            break
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Set up paths
    image_path = Path("data/surge/BE570JSSM7JK7WBKTXJP9EC0PHDN.JPEG")
    output_path = Path("masks/surge_loader_mask.png")
    
    # Create mask
    create_mask(image_path, output_path) 