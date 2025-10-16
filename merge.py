import os
import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse
import yaml
from dotmap import DotMap

import clip
from utils.Augmentation import get_augmentation
from utils.Text_Prompt import text_prompt
from modules.Visual_Prompt import visual_prompt
from datasets import Action_DATASETS  # For label list reading

from clip.simple_tokenizer import SimpleTokenizer


class TextCLIP(torch.nn.Module):
    def __init__(self, model):
        super(TextCLIP, self).__init__()
        self.model = model

    def forward(self, text):
        return self.model.encode_text(text)


class ImageCLIP(torch.nn.Module):
    def __init__(self, model):
        super(ImageCLIP, self).__init__()
        self.model = model

    def forward(self, image):
        return self.model.encode_image(image)


def extract_uniform_frames(video_path, output_dir, num_segments=12, image_tmpl="frame_{:04d}.jpg"):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames < num_segments:
        raise ValueError(f"Video has only {total_frames} frames, less than required {num_segments}.")

    frame_indices = np.linspace(0, total_frames - 1, num_segments, dtype=int)

    saved = 0
    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        if i in frame_indices:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            out_path = os.path.join(output_dir, image_tmpl.format(saved + 1))
            cv2.imwrite(out_path, frame_rgb)
            saved += 1

    cap.release()
    print(f"[INFO] Saved {saved} frames to {output_dir}")


def load_video_frames(folder_path, image_tmpl, num_segments, transform):
    frames = []
    for i in range(1, num_segments + 1):
        path = os.path.join(folder_path, image_tmpl.format(i))
        img = Image.open(path).convert('RGB')
        if transform:
            transformed = transform([img])  # should return a list
            if isinstance(transformed, list):
                img = transformed[0]
            else:
                img = transformed  # fallback
        frames.append(img)
    return torch.stack(frames)  # [T, C, H, W]




def predict_single_video(video_tensor, model, fusion_model, text_features, classes, device, num_text_aug):
    model.eval()
    fusion_model.eval()

    with torch.no_grad():
        # Ensure input shape is [1, T, C, H, W]
        if video_tensor.ndim == 4:  # [T, C, H, W]
            video_tensor = video_tensor.unsqueeze(0)
        elif video_tensor.ndim != 5:
            raise ValueError(f"Expected video tensor to be 4D or 5D, got {video_tensor.ndim}D instead.")
        
        video_tensor = video_tensor.to(device)
        B, T, C, H, W = video_tensor.shape
        image_input = video_tensor.view(-1, C, H, W)

        # Encode image
        image_features = model.encode_image(image_input).view(B, T, -1)
        image_features = fusion_model(image_features)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        # Compute similarity and average over text augmentations
        similarity = 100.0 * image_features @ text_features.T
        similarity = similarity.view(B, num_text_aug, -1).softmax(dim=-1)
        similarity = similarity.mean(dim=1)

        # Top-1 predictions
        values_1, indices_1 = similarity.topk(1, dim=-1)
        predicted_indices = indices_1.squeeze().tolist()
        confidence_scores = values_1.squeeze().tolist()

        if isinstance(predicted_indices, int):
            predicted_indices = [predicted_indices]
        if isinstance(confidence_scores, float):
            confidence_scores = [confidence_scores]

        predicted_labels = []
        for idx in predicted_indices:
            if isinstance(classes, torch.Tensor):
                predicted_class = classes[idx].cpu().numpy().flatten().tolist()
                tokenizer = SimpleTokenizer()
                decoded_label = tokenizer.decode(predicted_class)
                predicted_labels.append(decoded_label)
            else:
                predicted_labels.append(classes[idx])

        return list(zip(predicted_labels, confidence_scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
    parser.add_argument('--video_path', type=str, required=True, help='Path to input video')
    parser.add_argument('--output_dir', type=str, default='./frames', help='Directory to save extracted frames')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    config = DotMap(config)

    # Setup device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load CLIP model
    model, clip_state_dict = clip.load(config.network.arch, device=device, jit=False, 
                                       tsm=config.network.tsm, T=config.data.num_segments,
                                       dropout=config.network.drop_out, emb_dropout=config.network.emb_dropout)

    fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, config.data.num_segments)
    print(model)
    model_text = TextCLIP(model)
    model_image = ImageCLIP(model)

    model_text = torch.nn.DataParallel(model_text).to(device)
    model_image = torch.nn.DataParallel(model_image).to(device)
    fusion_model = torch.nn.DataParallel(fusion_model).to(device)

    model_text.float()
    model_image.float()

    # Load pretrained weights
    if config.pretrain and os.path.isfile(config.pretrain):
        print(f"[INFO] Loading checkpoint: {config.pretrain}")
        checkpoint = torch.load(config.pretrain, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
        del checkpoint
    else:
        print(f"[WARN] No checkpoint found at {config.pretrain}")

    # Extract frames
    extract_uniform_frames(args.video_path, args.output_dir, num_segments=config.data.num_segments,
                           image_tmpl=config.data.image_tmpl)

    # Build transform
    transform = get_augmentation(False, config)

    # Load frames
    video_tensor = load_video_frames(args.output_dir, config.data.image_tmpl, config.data.num_segments, transform)

    # Load labels & prompts
    dummy_dataset = Action_DATASETS(config.data.val_list, config.data.label_list, 
                                    num_segments=config.data.num_segments, image_tmpl=config.data.image_tmpl,
                                    transform=transform, random_shift=False, test_mode=True)
    classes, num_text_aug, _ = text_prompt(dummy_dataset)
    text_inputs = classes.to(device)
    text_features = model.encode_text(text_inputs)

    # Predict
    print(video_tensor)
    results = predict_single_video(video_tensor, model, fusion_model, text_features, classes, device, num_text_aug)

    print("\n--- Prediction Result ---")
    for label, confidence in results:
        print(f"Predicted Action = {label}, Confidence = {confidence:.2f}")


if __name__ == '__main__':
    main()

































































# import os
# import cv2
# import torch
# import clip
# import torch.nn as nn
# import numpy as np
# from tqdm import tqdm
# from pathlib import Path
# import argparse
# from PIL import Image
# from torchvision import transforms

# # Visual Prompt Module
# class visual_prompt(nn.Module):
#     def __init__(self, sim_header, clip_state_dict, num_segments):
#         super(visual_prompt, self).__init__()
#         self.sim_header = sim_header
#         self.num_segments = num_segments
        
#         if sim_header == "meanP":
#             self.aggregate = lambda x: torch.mean(x, dim=1)
#         elif sim_header == "LSTM":
#             self.lstm = nn.LSTM(input_size=512, hidden_size=512, num_layers=1, batch_first=True)
#             self.aggregate = lambda x: self.lstm(x)[0][:, -1, :]
#         else:
#             self.aggregate = lambda x: torch.mean(x, dim=1)
    
#     def forward(self, x):
#         return self.aggregate(x)

# # Load custom pretrained model
# def load_custom_model(checkpoint_path, device, num_segments=8, sim_header="meanP"):
#     model, _ = clip.load("ViT-B/16", device=device, jit=False)
#     visual_encoder = model.visual
#     text_encoder = model.encode_text
#     fusion_model = visual_prompt(sim_header, None, num_segments)

#     class CustomActionCLIP(nn.Module):
#         def __init__(self, visual_encoder, fusion_model, text_encoder):
#             super().__init__()
#             self.visual_encoder = visual_encoder
#             self.fusion = fusion_model
#             self.text_encoder = text_encoder

#         def encode_image(self, x):
#             x = self.visual_encoder(x)
#             x = x.view(1, num_segments, -1)
#             x = self.fusion(x)
#             return x / x.norm(dim=-1, keepdim=True)

#         def encode_text(self, text):
#             x = self.text_encoder(text)
#             return x / x.norm(dim=-1, keepdim=True)

#     model = CustomActionCLIP(visual_encoder, fusion_model, text_encoder)
    
#     state_dict = torch.load(checkpoint_path, map_location=device)

#     # FIX: Load either plain state_dict or wrapped under "model"
#     if isinstance(state_dict, dict) and "model" in state_dict:
#         state_dict = state_dict["model"]

#     model.load_state_dict(state_dict, strict=False)
#     model.to(device)
#     model.eval()
#     return model

# # Extract frames from video
# def extract_frames(video_path, num_segments=8):
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print(f"Error: Could not open video file {video_path}")
#         return None

#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     indices = np.linspace(0, total_frames - 1, num_segments, dtype=int)

#     frames = []
#     for idx in indices:
#         cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
#         ret, frame = cap.read()
#         if ret:
#             frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             frames.append(frame)
#         else:
#             print(f"Warning: Could not read frame {idx}")

#     cap.release()

#     if len(frames) == 0:
#         print("Error: No frames extracted.")
#         return None

#     while len(frames) < num_segments:
#         frames.append(frames[-1])

#     return frames

# # Preprocess frames for CLIP
# def preprocess_frames(frames, preprocess_transform):
#     processed = []
#     for frame in frames:
#         img = Image.fromarray(frame)
#         processed.append(preprocess_transform(img))
#     return torch.stack(processed)

# # Generate text prompts
# def text_prompt(action_classes):
#     return [f"a video of a person {action}" for action in action_classes]

# # Inference function
# def inference_video(video_path, checkpoint_path, action_classes, num_segments=8, sim_header="meanP", device=None):
#     if device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     print(f"Using device: {device}")
#     print(f"Extracting frames from: {video_path}")
#     frames = extract_frames(video_path, num_segments=num_segments)
#     if frames is None:
#         return None

#     print(f"Loading custom model from: {checkpoint_path}")
#     model = load_custom_model(checkpoint_path, device, num_segments, sim_header)

#     _, preprocess = clip.load("ViT-B/16", device=device)  # Only for transforms
#     processed_frames = preprocess_frames(frames, preprocess).to(device)

#     text_prompts = text_prompt(action_classes)
#     text_tokens = clip.tokenize(text_prompts).to(device)

#     with torch.no_grad():
#         image_features = model.encode_image(processed_frames)
#         text_features = model.encode_text(text_tokens)

#         similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
#         values, indices = similarity.topk(3, dim=-1)

#         results = []
#         for i in range(3):
#             idx = indices[0, i].item()
#             confidence = values[0, i].item() * 100
#             results.append((action_classes[idx], confidence))

#     return results

# # CLI interface
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--video", type=str, required=True, help="Path to video file")
#     parser.add_argument("--ckpt", type=str, required=True, help="Path to pretrained model checkpoint")
#     parser.add_argument("--segments", type=int, default=8, help="Number of segments")
#     parser.add_argument("--sim_header", type=str, default="meanP", help="Similarity header (meanP, LSTM, etc.)")
#     args = parser.parse_args()

#     # Action labels — customize if needed
#     action_classes = [
#         "Burglary", "Explosion", "Fighting", "NormalVideos", "RoadAccidents", 
#         "Robbery", "Shooting", "ShopLifting", "Stealing"
#     ]

#     results = inference_video(
#         video_path=args.video,
#         checkpoint_path=args.ckpt,
#         action_classes=action_classes,
#         num_segments=args.segments,
#         sim_header=args.sim_header
#     )

#     if results:
#         print("\nPrediction Results:")
#         print("-" * 40)
#         for i, (action, confidence) in enumerate(results):
#             print(f"#{i+1}: Action = {action}, Confidence = {confidence:.2f}%")
#     else:
#         print("Inference failed.")



































































































# import os
# import cv2
# import torch
# import torch.nn as nn
# import numpy as np
# from tqdm import tqdm
# from pathlib import Path
# import argparse
# import yaml
# from PIL import Image
# import csv
# from torchvision import transforms
# import clip  # Keep this for now, we'll make loading the model optional

# # Visual Prompt Module (simplified placeholder)
# class visual_prompt(nn.Module):
#     def __init__(self, sim_header, clip_state_dict, num_segments):
#         super(visual_prompt, self).__init__()
#         self.sim_header = sim_header
#         self.num_segments = num_segments
        
#         if sim_header == "meanP":
#             self.aggregate = lambda x: torch.mean(x, dim=1)
#         elif sim_header == "LSTM":
#             self.lstm = nn.LSTM(input_size=512, hidden_size=512, num_layers=1, batch_first=True)
#             self.aggregate = lambda x: self.lstm(x)[0][:, -1, :]
#         else:  # Default to mean pooling
#             self.aggregate = lambda x: torch.mean(x, dim=1)
    
#     def forward(self, x):
#         return self.aggregate(x)

# # Text and Image CLIP Modules
# class TextCLIP(nn.Module):
#     def __init__(self, model):
#         super(TextCLIP, self).__init__()
#         self.model = model

#     def forward(self, text):
#         return self.model.encode_text(text)

# class ImageCLIP(nn.Module):
#     def __init__(self, model):
#         super(ImageCLIP, self).__init__()
#         self.model = model

#     def forward(self, image):
#         return self.model.encode_image(image)

# # Function to load class labels from CSV
# def load_class_labels(csv_path):
#     class_labels = {}
    
#     try:
#         with open(csv_path, 'r') as f:
#             csv_reader = csv.reader(f)
#             header = next(csv_reader, None)  # Skip header if exists
            
#             # Try to determine the CSV format
#             if header and len(header) >= 2:
#                 id_idx = 0
#                 label_idx = 1
#                 # Try to find columns that might contain IDs and labels
#                 for i, col in enumerate(header):
#                     col_lower = col.lower()
#                     if 'id' in col_lower or 'class' in col_lower and 'name' not in col_lower:
#                         id_idx = i
#                     if 'label' in col_lower or 'name' in col_lower or 'action' in col_lower:
#                         label_idx = i
#             else:
#                 # If no header or couldn't determine, assume first column is ID, second is label
#                 id_idx = 0
#                 label_idx = 1
#                 if header:  # If we mistakenly read the first data row as header, put it back
#                     class_labels[header[id_idx]] = header[label_idx]
            
#             # Read the rest of the rows
#             for row in csv_reader:
#                 if len(row) > max(id_idx, label_idx):
#                     class_id = row[id_idx]
#                     class_name = row[label_idx]
#                     class_labels[class_id] = class_name
        
#         # Convert to list ordered by class ID
#         ordered_labels = []
#         for i in range(len(class_labels)):
#             str_i = str(i)
#             if str_i in class_labels:
#                 ordered_labels.append(class_labels[str_i])
#             else:
#                 print(f"Warning: Class ID {i} not found in CSV file")
#                 ordered_labels.append(f"Unknown_{i}")
        
#         print(f"Loaded {len(ordered_labels)} class labels from {csv_path}")
#         return ordered_labels
        
#     except Exception as e:
#         print(f"Error loading class labels from CSV: {e}")
#         return None

# # Function to extract frames from a video
# def extract_frames(video_path, num_segments=8):
#     # Open the video file
#     cap = cv2.VideoCapture(video_path)
    
#     if not cap.isOpened():
#         print(f"Error: Could not open video file {video_path}")
#         return None
    
#     # Get the total number of frames in the video
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     print(f"Total number of frames in video: {total_frames}")
    
#     # Calculate frame indices to extract (evenly distributed)
#     if total_frames <= num_segments:
#         # If we have fewer frames than segments, duplicate some frames
#         indices = np.linspace(0, total_frames-1, num_segments, dtype=int)
#     else:
#         # Otherwise, pick evenly spaced frames
#         indices = np.linspace(0, total_frames-1, num_segments, dtype=int)
    
#     frames = []
#     for idx in indices:
#         cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
#         ret, frame = cap.read()
#         if ret:
#             # Convert BGR to RGB
#             frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             frames.append(frame)
#         else:
#             print(f"Warning: Could not read frame {idx}")
    
#     cap.release()
    
#     if len(frames) == 0:
#         print("Error: No frames extracted from video")
#         return None
        
#     # If we couldn't extract enough frames, duplicate the last one
#     while len(frames) < num_segments:
#         frames.append(frames[-1])
        
#     return frames

# # Function to preprocess frames
# def preprocess_frames(frames):
#     # Standard preprocessing for most models
#     preprocess_transform = transforms.Compose([
#         transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
#         transforms.CenterCrop(224),
#         transforms.ToTensor(),
#         transforms.Normalize((0.48145466, 0.4578275, 0.40821073), 
#                             (0.26862954, 0.26130258, 0.27577711))
#     ])
    
#     processed_frames = []
#     for frame in frames:
#         # Convert to PIL Image for preprocessing
#         pil_img = Image.fromarray(frame)
#         processed_frame = preprocess_transform(pil_img)
#         processed_frames.append(processed_frame)
    
#     # Stack frames into a tensor
#     frames_tensor = torch.stack(processed_frames)
#     return frames_tensor

# # Text prompt function (simplified)
# def text_prompt(action_classes):
#     text_inputs = []
#     for action in action_classes:
#         text = f"a video of a person {action}"
#         text_inputs.append(text)
    
#     return text_inputs

# # Main inference function
# def inference_video(video_path, model_path, labels_path, num_segments=8, use_clip=False, device=None):
#     if device is None:
#         device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
#     print(f"Using device: {device}")
    
#     # Step 1: Load class labels from CSV
#     action_classes = load_class_labels(labels_path)
#     if action_classes is None or len(action_classes) == 0:
#         print("Failed to load class labels. Exiting.")
#         return None
    
#     # Step 2: Extract frames from the video
#     print(f"Extracting frames from {video_path}...")
#     video_frames = extract_frames(video_path, num_segments)
    
#     if video_frames is None:
#         print("Failed to extract frames. Exiting.")
#         return None
    
#     print(f"Successfully extracted {len(video_frames)} frames")
    
#     # Step 3: Load model and preprocess frames
#     print(f"Loading model from {model_path}...")
    
#     try:
#         if use_clip:
#             # Use CLIP model
#             model, _ = clip.load("ViT-B/32", device=device, jit=False)
#             print("CLIP model loaded successfully")
            
#             # Create fusion model for temporal features
#             fusion_model = visual_prompt("meanP", None, num_segments)
#             fusion_model = fusion_model.to(device)
            
#             # Preprocess frames
#             processed_frames = preprocess_frames(video_frames)
#             processed_frames = processed_frames.to(device)
            
#             # Encode text prompts
#             text_prompts = text_prompt(action_classes)
#             text_tokens = clip.tokenize(text_prompts).to(device)
            
#             with torch.no_grad():
#                 # Encode text
#                 text_features = model.encode_text(text_tokens)
#                 text_features /= text_features.norm(dim=-1, keepdim=True)
                
#                 # Encode images
#                 image_features = model.encode_image(processed_frames)
#                 image_features = image_features.view(1, num_segments, -1)  # Batch size of 1
                
#                 # Apply temporal fusion
#                 image_features = fusion_model(image_features)
#                 image_features /= image_features.norm(dim=-1, keepdim=True)
                
#                 # Compute similarity
#                 similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
                
#                 # Get top prediction
#                 values, indices = similarity.topk(3, dim=-1)
                
#                 # Return results
#                 results = []
#                 for i in range(min(3, len(action_classes))):  # Top 3 predictions or fewer if fewer classes
#                     idx = indices[0, i].item()
#                     confidence = values[0, i].item() * 100  # Convert to percentage
#                     action = action_classes[idx]
#                     results.append((action, confidence))
                
#                 return results
#         else:
#             # Load custom model (PyTorch saved model)
#             checkpoint = torch.load(model_path, map_location=device)
            
#             # Try different ways to load the model based on common PyTorch saving patterns
#             if 'model' in checkpoint:
#                 model_state_dict = checkpoint['model']
#             elif 'model_state_dict' in checkpoint:
#                 model_state_dict = checkpoint['model_state_dict']
#             elif 'state_dict' in checkpoint:
#                 model_state_dict = checkpoint['state_dict']
#             else:
#                 model_state_dict = checkpoint  # Assume it's just the state dict
                
#             # Try to determine if we have separate model and fusion model
#             if 'fusion_model_state_dict' in checkpoint:
#                 fusion_model_state_dict = checkpoint['fusion_model_state_dict']
#                 # Create models and load state dicts
#                 model = TextCLIP(torch.nn.Module())  # Placeholder
#                 fusion_model = visual_prompt("meanP", None, num_segments)
                
#                 # Try to load state dicts - might need adjustments based on your model's architecture
#                 try:
#                     model.load_state_dict(model_state_dict)
#                     fusion_model.load_state_dict(fusion_model_state_dict)
#                 except Exception as e:
#                     print(f"Warning: Could not load model state dicts directly: {e}")
#                     print("Trying to load using a more flexible approach...")
                    
#                     # More flexible loading that ignores missing keys
#                     model = torch.nn.Module()  # Generic module
#                     fusion_model = visual_prompt("meanP", None, num_segments)
#             else:
#                 # Assume it's a single model
#                 model = torch.nn.Module()  # Generic module
#                 try:
#                     model.load_state_dict(model_state_dict)
#                 except Exception as e:
#                     print(f"Warning: Could not load model state dict directly: {e}")
#                     print("Please ensure your model file is compatible.")
#                     return None
                
#                 # Create a simple fusion model
#                 fusion_model = visual_prompt("meanP", None, num_segments)
            
#             # Move models to device
#             model = model.to(device)
#             fusion_model = fusion_model.to(device)
#             model.eval()
#             fusion_model.eval()
            
#             # Preprocess frames
#             processed_frames = preprocess_frames(video_frames)
#             processed_frames = processed_frames.to(device)
            
#             # Process frames with the model
#             try:
#                 with torch.no_grad():
#                     # This is a generic inference - adjust based on your model's expected input/output
#                     if hasattr(model, 'encode_image'):
#                         # If model has CLIP-like interface
#                         image_features = model.encode_image(processed_frames)
#                         image_features = image_features.view(1, num_segments, -1)
#                         image_features = fusion_model(image_features)
                        
#                         # Generate predictions - this is model-specific and may need adjustment
#                         if hasattr(model, 'encode_text'):
#                             # CLIP-like text comparison
#                             text_prompts = text_prompt(action_classes)
#                             text_tokens = clip.tokenize(text_prompts).to(device)
#                             text_features = model.encode_text(text_tokens)
#                             text_features /= text_features.norm(dim=-1, keepdim=True)
#                             image_features /= image_features.norm(dim=-1, keepdim=True)
#                             similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
#                             values, indices = similarity.topk(3, dim=-1)
#                         else:
#                             # Direct classification
#                             logits = model.classify(image_features)
#                             values, indices = logits.softmax(dim=-1).topk(3, dim=-1)
#                     else:
#                         # Generic forward pass
#                         outputs = model(processed_frames)
#                         if isinstance(outputs, tuple):
#                             outputs = outputs[0]  # Take first output if model returns multiple
                        
#                         # Apply fusion model if needed
#                         if outputs.dim() > 2:
#                             outputs = outputs.view(1, num_segments, -1)
#                             outputs = fusion_model(outputs)
                        
#                         # Get predictions
#                         if outputs.size(-1) == len(action_classes):
#                             values, indices = outputs.softmax(dim=-1).topk(3, dim=-1)
#                         else:
#                             print(f"Warning: Model output dimension ({outputs.size(-1)}) doesn't match number of classes ({len(action_classes)})")
#                             # Try to handle this gracefully
#                             values, indices = outputs.softmax(dim=-1).topk(min(3, outputs.size(-1)), dim=-1)
                
#                 # Return results
#                 results = []
#                 for i in range(min(3, len(action_classes), indices.size(-1))):
#                     idx = indices[0, i].item()
#                     if idx < len(action_classes):
#                         confidence = values[0, i].item() * 100  # Convert to percentage
#                         action = action_classes[idx]
#                         results.append((action, confidence))
                
#                 return results
                    
#             except Exception as e:
#                 print(f"Error during inference with custom model: {e}")
#                 print("Using custom models requires the model architecture to match the processing code.")
#                 print("Consider using the CLIP model option for more reliable results.")
#                 return None
            
#     except Exception as e:
#         print(f"Error loading model: {e}")
#         return None

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Action recognition on a single video")
#     parser.add_argument('--video', type=str, required=True, help='Path to video file')
#     parser.add_argument('--model', type=str, required=True, help='Path to model file (best.pt)')
#     parser.add_argument('--labels', type=str, required=True, help='Path to CSV file with class labels')
#     parser.add_argument('--segments', type=int, default=8, help='Number of video segments to use')
#     parser.add_argument('--use-clip', action='store_true', help='Use CLIP model instead of custom model')
    
#     args = parser.parse_args()
    
#     # Run inference
#     results = inference_video(
#         args.video, 
#         args.model, 
#         args.labels, 
#         num_segments=args.segments,
#         use_clip=args.use_clip
#     )
    
#     if results:
#         print("\nPrediction Results:")
#         print("-" * 40)
#         for i, (action, confidence) in enumerate(results):
#             print(f"#{i+1}: Action = {action}, Confidence = {confidence:.2f}%")
#     else:
#         print("Inference failed.")