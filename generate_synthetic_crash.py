import cv2
import numpy as np
import os

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(data_dir, exist_ok=True)
dest = os.path.join(data_dir, "synthetic_crash.mp4")

width, height = 640, 360
fps = 30
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(dest, fourcc, fps, (width, height))

# 100 frames total. Crash happens at frame 60.
for i in range(100):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Car 1: Moves right
    c1_x = 100 + i * 5
    c1_y = 180
    
    # Car 2: Moves left
    c2_x = 540 - i * 5
    c2_y = 180
    
    # After frame 60, they crash and stop moving entirely.
    if i > 60:
        c1_x = 100 + 60 * 5 
        c1_y = 180
        c2_x = 540 - 60 * 5
        c2_y = 180
        
        # After crashing, they ricochet slightly (severe direction change)
        if i > 65:
            c1_y -= (i-65)*2
            c2_y += (i-65)*2
            c1_x -= (i-65)*1
            c2_x += (i-65)*1
            
    # Draw cars
    cv2.rectangle(frame, (int(c1_x), int(c1_y)), (int(c1_x+60), int(c1_y+40)), (0, 0, 255), -1) # Red Car
    cv2.rectangle(frame, (int(c2_x), int(c2_y)), (int(c2_x+60), int(c2_y+40)), (255, 0, 0), -1) # Blue Car
    
    out.write(frame)

out.release()
print(f"Synthetic crash video generated at: {dest}")
