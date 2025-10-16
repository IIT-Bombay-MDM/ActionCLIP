# import os
# import numpy as np
# import torch
# import torchvision.transforms as transforms
# from PIL import Image
# from submodlib.functions.facilityLocation import FacilityLocationFunction
# import clip

# # Force CPU execution
# device = "cpu"

# # Load CLIP model (ensure correct loading)
# model, _ = clip.load("ViT-B/16", device=device, jit=False)  # Ignore the second return value
# image_encoder = model.visual  # Use only the image encoder
# image_encoder.eval()  # Set to evaluation mode

# # Define preprocessing manually (Standard CLIP preprocessing)
# preprocess_fn = transforms.Compose([
#     transforms.Resize((224, 224)),  # Resize to CLIP input size
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
# ])

# # Paths
# parent_frames_folder = "/home/omwagh/ActionCLIP/Dataset/Frames/StealingFrames"
# parent_selected_folder = "/home/omwagh/ActionCLIP/Selected_frames2/StealingFrames"
# num_selected = 16  # Change as needed

# # Process each subfolder in the parent folder
# for subfolder in sorted(os.listdir(parent_frames_folder)):
#     subfolder_path = os.path.join(parent_frames_folder, subfolder)

#     if not os.path.isdir(subfolder_path):
#         continue

#     selected_folder_path = os.path.join(parent_selected_folder, subfolder)
#     os.makedirs(selected_folder_path, exist_ok=True)

#     frame_files = sorted([os.path.join(subfolder_path, f) for f in os.listdir(subfolder_path) if f.endswith(('.jpg', '.png'))])

#     if not frame_files:
#         print(f"No frames found in {subfolder_path}. Skipping...")
#         continue

#     feature_matrix = []
#     frame_images = []

#     for frame_path in frame_files:
#         image = Image.open(frame_path).convert("RGB")
#         frame_images.append(image)  # Store images
#         img_tensor = preprocess_fn(image).unsqueeze(0)  # Apply manual preprocessing

#         with torch.no_grad():
#             features = image_encoder(img_tensor).numpy().squeeze()  # Extract features

#         feature_matrix.append(features)

#     feature_matrix = np.array(feature_matrix)

#     # Use Facility Location for selecting multiple representative frames
#     fb_function = FacilityLocationFunction(n=len(feature_matrix), mode="dense", data=feature_matrix, metric="cosine")
#     selected_indices = fb_function.maximize(budget=num_selected, optimizer="NaiveGreedy")
#     selected_indices = sorted([t[0] for t in selected_indices])

#     # Save the selected frames
#     for i, idx in enumerate(selected_indices, start=1):
#         selected_frame = frame_images[idx]
#         save_path = os.path.join(selected_folder_path, f"frame_{i:04d}.jpg")
#         selected_frame.save(save_path)

#     print(f"Selected representative frames saved in: {selected_folder_path}")

# print("Processing complete for all folders.")








import os
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from submodlib.functions.facilityLocation import FacilityLocationFunction
import clip

# Set device to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load CLIP model on GPU
model, _ = clip.load("ViT-B/16", device=device, jit=False)  # Ignore the second return value
image_encoder = model.visual  # Use only the image encoder
image_encoder.eval()  # Set to evaluation mode

# Define preprocessing manually (Standard CLIP preprocessing)
preprocess_fn = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize to CLIP input size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
])

# Paths
parent_frames_folder = "/home/omwagh/ActionCLIP/Dataset/Frames/StealingFrames"
parent_selected_folder = "/home/omwagh/ActionCLIP/Selected_frames8(usingCLIP)/StealingFrames"
num_selected = 8  # Change as needed

# Process each subfolder in the parent folder
for subfolder in sorted(os.listdir(parent_frames_folder)):
    subfolder_path = os.path.join(parent_frames_folder, subfolder)

    if not os.path.isdir(subfolder_path):
        continue

    selected_folder_path = os.path.join(parent_selected_folder, subfolder)
    os.makedirs(selected_folder_path, exist_ok=True)

    frame_files = sorted([os.path.join(subfolder_path, f) for f in os.listdir(subfolder_path) if f.endswith(('.jpg', '.png'))])

    if not frame_files:
        print(f"No frames found in {subfolder_path}. Skipping...")
        continue

    feature_matrix = []
    frame_images = []

    for frame_path in frame_files:
        image = Image.open(frame_path).convert("RGB")
        frame_images.append(image)  # Store images
        img_tensor = preprocess_fn(image).unsqueeze(0).to(device)  # Apply preprocessing and move to GPU

        with torch.no_grad():
            features = image_encoder(img_tensor.half()).cpu().numpy().squeeze()  # Extract features and move back to CPU

        feature_matrix.append(features)

    feature_matrix = np.array(feature_matrix)

    # Use Facility Location for selecting multiple representative frames
    fb_function = FacilityLocationFunction(n=len(feature_matrix), mode="dense", data=feature_matrix, metric="cosine")
    selected_indices = fb_function.maximize(budget=num_selected, optimizer="NaiveGreedy")
    selected_indices = sorted([t[0] for t in selected_indices])

    # Save the selected frames
    for i, idx in enumerate(selected_indices, start=1):
        selected_frame = frame_images[idx]
        save_path = os.path.join(selected_folder_path, f"frame_{i:04d}.jpg")
        selected_frame.save(save_path)

    print(f"Selected representative frames saved in: {selected_folder_path}")

print("Processing complete for all folders.")
