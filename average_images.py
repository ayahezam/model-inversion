import os
import re
import sys
from PIL import Image
import numpy as np
import shutil

images_dir = "wandb/latest-run/files/media/images"
output_dir = "final_results"
numberoftarget = 7  # <-- Set your target number here

# Create subdirectory for this target
target_dir = os.path.join(output_dir, f"target_{numberoftarget}")
os.makedirs(target_dir, exist_ok=True)

# Regex to match your filenames and extract the first number
pattern = re.compile(r"live_preview_(\d+)_.*\.(png|jpg|jpeg)$")
files = []
for fname in os.listdir(images_dir):
    match = pattern.match(fname)
    if match:
        idx = int(match.group(1))
        files.append((idx, fname))

# Sort by index
files.sort()

# Select every 50th image (49, 99, 149, ...)
selected = [fname for idx, fname in files if (idx + 1) % 50 == 0]

if not selected:
    print("No images found matching the criteria.")
    sys.exit(1)

# Copy selected images to the target directory and average them
accum = None
for fname in selected:
    src_path = os.path.join(images_dir, fname)
    dst_path = os.path.join(target_dir, fname)
    shutil.copy2(src_path, dst_path)
    img = Image.open(src_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    if accum is None:
        accum = arr
    else:
        accum += arr

avg = (accum / len(selected)).astype(np.uint8)
avg_img = Image.fromarray(avg)
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, f"average_target{numberoftarget}.png")
avg_img.save(output_path)
print(f"Saved averaged image as {output_path}")
print(f"Copied {len(selected)} images to {target_dir}")