import cv2
import os
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from submodlib.functions.facilityLocation import FacilityLocationFunction
from torchvision import models

# Path to the parent folder containing multiple subfolders of frames
parent_frames_folder = "/home/omwagh/ActionCLIP/Dataset/Frames/BurglaryFrames"

# Path to the parent folder where selected frames will be saved
parent_selected_folder = "/home/omwagh/ActionCLIP/Selected_frames/BurglaryFrames"

# Number of representative frames to select per folder
num_selected = 16  # Change as needed

# Load a pre-trained ResNet model for feature extraction
model = models.resnet50(pretrained=True)
model = torch.nn.Sequential(*list(model.children())[:-1])  # Remove classification layer
model.eval()

# Transform for input images
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Process each subfolder in the parent folder
for subfolder in sorted(os.listdir(parent_frames_folder)):
    subfolder_path = os.path.join(parent_frames_folder, subfolder)

    # Ensure it's a directory
    if not os.path.isdir(subfolder_path):
        continue

    # Create corresponding output folder for selected frames
    selected_folder_path = os.path.join(parent_selected_folder, subfolder)
    os.makedirs(selected_folder_path, exist_ok=True)

    # Load all frame file paths in the subfolder
    frame_files = sorted([os.path.join(subfolder_path, f) for f in os.listdir(subfolder_path) if f.endswith(('.jpg', '.png'))])

    # Skip if no frames found
    if not frame_files:
        print(f"No frames found in {subfolder_path}. Skipping...")
        continue

    # Extract features for each frame
    feature_matrix = []
    frame_images = []

    for frame_path in frame_files:
        image = Image.open(frame_path).convert("RGB")
        frame_images.append(image)  # Store images
        img_tensor = transform(image).unsqueeze(0)  # Add batch dimension

        with torch.no_grad():
            features = model(img_tensor).squeeze().numpy()  # Extract features

        feature_matrix.append(features)

    # Convert feature matrix to NumPy array
    feature_matrix = np.array(feature_matrix)

    # Use Facility Location for selecting multiple representative frames
    fb_function = FacilityLocationFunction(n=len(feature_matrix), mode="dense", data=feature_matrix, metric="cosine")
    selected_indices = fb_function.maximize(budget=num_selected, optimizer="NaiveGreedy")
    selected_indices = sorted([t[0] for t in selected_indices])  # Sorted selected indices

    # Save the selected frames with format frame_0001.jpg, frame_0002.jpg, ...
    for i, idx in enumerate(selected_indices, start=1):
        selected_frame = frame_images[idx]
        save_path = os.path.join(selected_folder_path, f"frame_{i:04d}.jpg")  # frame_0001.jpg, frame_0002.jpg, etc.
        selected_frame.save(save_path)

    print(f"Selected representative frames saved in: {selected_folder_path}")

print("Processing complete for all folders.")
