import os
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from submodlib.functions.graphCutMutualInformation import GraphCutMutualInformationFunction
import clip

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load CLIP model
model, _ = clip.load("ViT-B/16", device=device, jit=False)
model.eval()
image_encoder = model.visual
text_encoder = model.encode_text

# CLIP preprocess
preprocess_fn = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
])

# Query (text)
query_text = "people trying to steal things"
with torch.no_grad():
    text_features = model.encode_text(clip.tokenize([query_text]).to(device)).cpu().numpy().squeeze()

# Paths
parent_frames_folder = "/home/omwagh/ActionCLIP/Dataset/Frames/StealingFrames"
parent_selected_folder = "/home/omwagh/ActionCLIP/Selected_frames16(query_based)/StealingFrames"
num_selected = 16

for subfolder in sorted(os.listdir(parent_frames_folder)):
    subfolder_path = os.path.join(parent_frames_folder, subfolder)
    if not os.path.isdir(subfolder_path):
        continue

    selected_folder_path = os.path.join(parent_selected_folder, subfolder)
    os.makedirs(selected_folder_path, exist_ok=True)

    frame_files = sorted([
        os.path.join(subfolder_path, f)
        for f in os.listdir(subfolder_path)
        if f.endswith(('.jpg', '.png'))
    ])

    if not frame_files:
        print(f"No frames in {subfolder_path}. Skipping...")
        continue

    feature_matrix = []
    frame_images = []

    for frame_path in frame_files:
        image = Image.open(frame_path).convert("RGB")
        frame_images.append(image)
        img_tensor = preprocess_fn(image).unsqueeze(0).to(device)

        with torch.no_grad():
            features = image_encoder(img_tensor.half()).cpu().numpy().squeeze()

        feature_matrix.append(features)

    feature_matrix = np.array(feature_matrix)

    # Query-based Facility Location selection
    fb_function = GraphCutMutualInformationFunction(
        n=len(feature_matrix),
        num_queries=1,
        data=feature_matrix,
        queryData=text_features.reshape(1, -1),
        metric="cosine"
    )
    selected_indices = fb_function.maximize(budget=num_selected, optimizer="NaiveGreedy")
    selected_indices = sorted([t[0] for t in selected_indices])

    # Save selected frames
    for i, idx in enumerate(selected_indices, start=1):
        selected_frame = frame_images[idx]
        save_path = os.path.join(selected_folder_path, f"frame_{i:04d}.jpg")
        selected_frame.save(save_path)

    print(f"Query-based selected frames saved in: {selected_folder_path}")

print("Query-based frame selection complete.")
