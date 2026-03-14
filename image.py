import cv2
import numpy as np
import time
import os
import math

def detect_skin(frame, hsv):
    lower_skin = np.array([0, 10, 50], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    return mask

def count_fingers(hand_mask, output_frame=None):
    """
    Count raised fingers from a binary hand mask using convex hull and convexity defects.
    
    Parameters:
        hand_mask (np.ndarray): Binary mask of the hand (white on black).
        output_frame (np.ndarray): Optional color frame to draw results on.
    
    Returns:
        int: Estimated number of raised fingers.
    """

    # Find contours
    contours, _ = cv2.findContours(hand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0

    # Get the largest contour assumed to be the hand
    hand_contour = max(contours, key=cv2.contourArea)

    # Convex hull and defects
    hull = cv2.convexHull(hand_contour, returnPoints=False)
    if len(hull) < 3:
        return 0  # Not enough points for defects

    defects = cv2.convexityDefects(hand_contour, hull)
    if defects is None:
        return 0

    finger_count = 0

    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        start = tuple(hand_contour[s][0])
        end = tuple(hand_contour[e][0])
        far = tuple(hand_contour[f][0])

        # Lengths of triangle sides
        a = math.dist(start, end)
        b = math.dist(start, far)
        c = math.dist(end, far)

        # Use cosine rule to compute angle
        if b * c == 0:  # avoid division by zero
            continue
        angle = math.acos((b**2 + c**2 - a**2) / (2 * b * c)) * (180 / np.pi)

        # Heuristics: angle < 90° and depth > threshold
        if angle < 90 and d > 10000:
            finger_count += 1
            if output_frame is not None:
                cv2.circle(output_frame, far, 6, (0, 255, 0), -1)

    if output_frame is not None:
        cv2.drawContours(output_frame, [hand_contour], -1, (255, 255, 0), 2)
        cv2.putText(output_frame, f"Fingers: {finger_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

    return finger_count   # Add one to include the thumb or remaining finger

def advanced_noise_processing(mask):
    blurred = cv2.medianBlur(mask, 9)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    closed = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=2)
    cv2.imshow('Skin Mask', mask)

    thresh = cv2.adaptiveThreshold(mask, 255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    gradient = cv2.morphologyEx(thresh, cv2.MORPH_GRADIENT, kernel)
    
    contours, hierarchy = cv2.findContours(gradient, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2:]
    filtered_mask = np.zeros_like(mask)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:
            cv2.drawContours(filtered_mask, [cnt], -1, 255, -1)
    return filtered_mask

def capture_and_display():
    # === CHANGE: Load images from local directory ===
    image_folder = r"c:\Users\Yara\Desktop\petit4\beaglebone\images"  
    # Make sure to create a folder named 'images' in the same directory
    image_files = [ f for f in os.listdir(image_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    if not image_files:
        print("No images found in the 'images' folder!")
        return

    for file in image_files:
        path = os.path.join(image_folder, file)
        frame = cv2.imread(path)

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        frame = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        if frame is None:
            print(f"Failed to load image {file}")
            continue

        frame = cv2.resize(frame, (320, 240))  # Optional: resize for consistency
        hsv_image = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        cv2.imshow("Original", frame)
        mask = detect_skin(frame, hsv_image)
        hand = advanced_noise_processing(mask)

        finger_count = count_fingers(hand, output_frame=frame)
        cv2.imshow("Result", frame)

        cv2.imshow('Noiseless Mask', hand)
        cv2.imshow("HSV", hsv_image)

        print(f"Processing {file}. Press any key to continue to next image or ESC to exit.")
        key = cv2.waitKey(0)
        if key == 27:  # ESC key
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    capture_and_display()
