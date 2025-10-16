# import os
# import cv2
# import torch
# import numpy as np
# from PIL import Image
# from tqdm import tqdm
# import argparse
# import yaml
# from dotmap import DotMap
# import requests  # Add requests for HTTP communication
# import clip
# from utils.Augmentation import get_augmentation
# from utils.Text_Prompt import text_prompt
# from modules.Visual_Prompt import visual_prompt
# from datasets import Action_DATASETS  # For label list reading
# from clip.simple_tokenizer import SimpleTokenizer
# import submodlib.functions as modfunc
# import math
# from torchvision import transforms

# print(torch.__version__)

# class TextCLIP(torch.nn.Module):
#     def __init__(self, model):
#         super(TextCLIP, self).__init__()
#         self.model = model

#     def forward(self, text):
#         return self.model.encode_text(text)


# class ImageCLIP(torch.nn.Module):
#     def __init__(self, model):
#         super(ImageCLIP, self).__init__()
#         self.model = model

#     def forward(self, image):
#         return self.model.encode_image(image)


# # Set device to GPU if available
# device = "cuda" if torch.cuda.is_available() else "cpu"

# def create_clip_preprocess():
#     """Create a proper CLIP preprocessing function"""
#     return transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], 
#                            std=[0.26862954, 0.26130258, 0.27577711])
#     ])

# # def predict_single_video(video_tensor, model, fusion_model, text_features, classes, device, num_text_aug):
# #     model.eval()
# #     fusion_model.eval()

# #     with torch.no_grad():
# #         # Ensure input shape is [1, T, C, H, W]
# #         if video_tensor.ndim == 4:  # [T, C, H, W]
# #             video_tensor = video_tensor.unsqueeze(0)
# #         elif video_tensor.ndim != 5:
# #             raise ValueError(f"Expected video tensor to be 4D or 5D, got {video_tensor.ndim}D instead.")
        
# #         video_tensor = video_tensor.to(device)
# #         B, T, C, H, W = video_tensor.shape
# #         image_input = video_tensor.view(-1, C, H, W)
# #         #n x chw 
# #         # Encode image
# #         image_features = model.encode_image(image_input).view(B, T, -1)
# #         image_features = fusion_model(image_features)
# #         image_features /= image_features.norm(dim=-1, keepdim=True)
# #         text_features /= text_features.norm(dim=-1, keepdim=True)

# #         # Compute similarity and average over text augmentations
# #         similarity = 100.0 * image_features @ text_features.T
# #         similarity = similarity.view(B, num_text_aug, -1).softmax(dim=-1)
# #         similarity = similarity.mean(dim=1)

# #         # Top-1 predictions
# #         values_1, indices_1 = similarity.topk(1, dim=-1)
# #         predicted_indices = indices_1.squeeze().tolist()
# #         confidence_scores = values_1.squeeze().tolist()

# #         if isinstance(predicted_indices, int):
# #             predicted_indices = [predicted_indices]
# #         if isinstance(confidence_scores, float):
# #             confidence_scores = [confidence_scores]

# #         predicted_labels = []
# #         for idx in predicted_indices:
# #             if isinstance(classes, torch.Tensor):
# #                 predicted_class = classes[idx].cpu().numpy().flatten().tolist()
# #                 tokenizer = SimpleTokenizer()
# #                 decoded_label = tokenizer.decode(predicted_class)
# #                 predicted_labels.append(decoded_label)
# #             else:
# #                 predicted_labels.append(classes[idx])

# #         return list(zip(predicted_labels, confidence_scores))





# def predict_single_video(video_tensor, model, fusion_model, text_features, classes, device, num_text_aug):
#     model.eval()
#     fusion_model.eval()

#     with torch.no_grad():
#         # Ensure input shape is [1, T, C, H, W]
#         if video_tensor.ndim == 4:  # [T, C, H, W]
#             video_tensor = video_tensor.unsqueeze(0)
#         elif video_tensor.ndim != 5:
#             raise ValueError(f"Expected video tensor to be 4D or 5D, got {video_tensor.ndim}D instead.")
        
#         video_tensor = video_tensor.to(device)
#         B, T, C, H, W = video_tensor.shape
#         image_input = video_tensor.view(-1, C, H, W)

#         # Encode image
#         image_features = model.encode_image(image_input).view(B, T, -1)
#         image_features = fusion_model(image_features)
#         image_features /= image_features.norm(dim=-1, keepdim=True)
#         text_features /= text_features.norm(dim=-1, keepdim=True)

#         # Compute similarity and average over text augmentations
#         similarity = 100.0 * image_features @ text_features.T
#         similarity = similarity.view(B, num_text_aug, -1).softmax(dim=-1)
#         similarity = similarity.mean(dim=1)

#         # Top-1 predictions
#         values_1, indices_1 = similarity.topk(1, dim=-1)
#         predicted_indices = indices_1.squeeze().tolist()
#         confidence_scores = values_1.squeeze().tolist()

#         if isinstance(predicted_indices, int):
#             predicted_indices = [predicted_indices]
#         if isinstance(confidence_scores, float):
#             confidence_scores = [confidence_scores]

#         predicted_labels = []
#         for idx in predicted_indices:
#             if isinstance(classes, torch.Tensor):
#                 predicted_class = classes[idx].cpu().numpy().flatten().tolist()
#                 tokenizer = SimpleTokenizer()
#                 decoded_label = tokenizer.decode(predicted_class)
#                 predicted_labels.append(decoded_label)
#             else:
#                 predicted_labels.append(classes[idx])

#         return list(zip(predicted_labels, confidence_scores))



# def load_video_frames(folder_path, image_tmpl, num_segments, transform):
#     frames = []
#     for i in range(1, num_segments + 1):
#         path = os.path.join(folder_path, image_tmpl.format(i))
#         img = Image.open(path).convert('RGB')
#         if transform:
#             transformed = transform([img])  # should return a list
#             if isinstance(transformed, list):
#                 img = transformed[0]
#             else:
#                 img = transformed  # fallback
#         frames.append(img)
#     return torch.stack(frames)  # [T, C, H, W]


# def qsubset(video_images, query, model, preprocess_func, device):
#     """
#     Fixed qsubset function - uses passed model and proper preprocessing
#     """
#     # Ensure we have a callable preprocessing function
#     if not callable(preprocess_func):
#         print("[WARN] preprocess_func is not callable, creating default CLIP preprocessing")
#         preprocess_func = create_clip_preprocess()
    
#     # Tokenize query and move to device
#     features = clip.tokenize(query).to(device)

#     with torch.no_grad():
#         text_features = model.encode_text(features)

#     embedd_query = text_features/text_features.norm(dim = -1, keepdim = True)

#     video_images_pil = [Image.fromarray(numpy_image.astype('uint8'),'RGB') for numpy_image in video_images]
    
#     # Process images with proper error handling
#     video_images_p = []
#     for img in video_images_pil:
#         try:
#             processed_img = preprocess_func(img).unsqueeze(0)
#             video_images_p.append(processed_img)
#         except Exception as e:
#             print(f"[ERROR] Failed to preprocess image: {e}")
#             continue
    
#     if not video_images_p:
#         print("[ERROR] No images could be processed")
#         return
    
#     video_images_input = torch.cat(video_images_p).to(device)  # Move to same device as model

#     with torch.no_grad():
#         image_features = model.encode_image(video_images_input)

#     featuremat = image_features/image_features.norm(dim = -1, keepdim = True)
#     num_selected = min(12, len(video_images))  # Don't select more than available

#     fb_function = modfunc.graphCutMutualInformation.GraphCutMutualInformationFunction(n = len(video_images),
#                                                                                                     num_queries = 1,  # We have 1 query, not len(query)
#                                                                                                     data = featuremat,
#                                                                                                     queryData = embedd_query,
#                                                                                                     metric = "cosine")

#     # Optimize using the greedy algorithm
#     selected_indices = fb_function.maximize(budget = num_selected, optimizer = "NaiveGreedy")

#     selectindu = [t[0] for t in selected_indices]
 
#     selectind = sorted(selectindu)

#     selected_images = [video_images[idx] for idx in selectind]
#     print("Subset selection completed")
    
#     def create_auto_collage(images, slide_size = (1280, 720), padding_color = (0, 0, 0)):
#         """Creates a collage from a list of images to fit a PowerPoint slide size."""
#         num_images = len(images)
        
#         # Determine optimal grid size (rows, cols)
#         cols = math.ceil(math.sqrt(num_images))  
#         rows = math.ceil(num_images / cols)  

#         # Compute individual image size to fit within slide dimensions
#         img_width = slide_size[0] // cols
#         img_height = slide_size[1] // rows
#         image_size = (img_width, img_height)

#         # Resize images
#         resized_images = [cv2.resize(img, image_size) for img in images]

#         # Ensure the last row is properly padded
#         total_images_needed = rows * cols
#         while len(resized_images) < total_images_needed:
#             # Create blank images for padding
#             blank_image = np.full((img_height, img_width, 3), padding_color, dtype=np.uint8)
#             resized_images.append(blank_image)

#         # Create rows of images
#         row_images = [np.hstack(resized_images[i * cols:(i + 1) * cols]) for i in range(rows)]

#         # Ensure all rows have the same width
#         for i in range(len(row_images)):
#             if row_images[i].shape[1] < slide_size[0]:  # If width is less, pad it
#                 padding_width = slide_size[0] - row_images[i].shape[1]
#                 padding = np.full((img_height, padding_width, 3), padding_color, dtype=np.uint8)
#                 row_images[i] = np.hstack([row_images[i], padding])

#         # Stack all rows to form the final collage
#         collage = np.vstack(row_images)
#         return collage

#     # Create and save collage
#     collage = create_auto_collage(selected_images)
#     cv2.imwrite(f"{query} and {num_selected}.jpg", collage)


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
#     parser.add_argument('--video_path', type=str, required=True, help='Path to input video')
#     parser.add_argument('--sam2_url', type=str, default='http://127.0.0.1:5000/process', help='URL to trigger SAM2 demo')
#     args = parser.parse_args()

#     # Load config
#     with open(args.config, 'r') as f:
#         config = yaml.safe_load(f)
#     config = DotMap(config)

#     # Setup device
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#     # Load CLIP model
#     model, clip_state_dict = clip.load(config.network.arch, device=device, jit=False, 
#                                        tsm=config.network.tsm, T=config.data.num_segments,
#                                        dropout=config.network.drop_out, emb_dropout=config.network.emb_dropout)

#     # Create preprocessing function
#     preprocess_func = create_clip_preprocess()
    
#     # Try to load standard CLIP preprocessing if available
#     try:
#         import clip as standard_clip
#         _, standard_preprocess = standard_clip.load("ViT-B/32", device="cpu", jit=False)
#         if callable(standard_preprocess):
#             preprocess_func = standard_preprocess
#             print("[INFO] Using standard CLIP preprocessing")
#         else:
#             print("[WARN] Standard CLIP preprocessing not callable, using custom preprocessing")
#     except Exception as e:
#         print(f"[WARN] Could not load standard CLIP preprocessing: {e}")
#         print("[INFO] Using custom CLIP preprocessing")

#     fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, config.data.num_segments)
    
#     model_text = TextCLIP(model)
#     model_image = ImageCLIP(model)

#     model_text = torch.nn.DataParallel(model_text).to(device)
#     model_image = torch.nn.DataParallel(model_image).to(device)
#     fusion_model = torch.nn.DataParallel(fusion_model).to(device)

#     model_text.float()
#     model_image.float()

#     # Load pretrained weights
#     if config.pretrain and os.path.isfile(config.pretrain):
#         print(f"[INFO] Loading checkpoint: {config.pretrain}")
#         checkpoint = torch.load(config.pretrain, map_location=device)
#         model.load_state_dict(checkpoint['model_state_dict'])
#         fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
#         del checkpoint
#     else:
#         print(f"[WARN] No checkpoint found at {config.pretrain}")
    
#     transform = get_augmentation(False, config)
    
#     # Process video
#     cap = cv2.VideoCapture(args.video_path)
#     i = 0
#     frame_list = []
#     global_frame_list = []
    
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         global_frame_list.append(frame)
#         i += 1
        
#         if i % 30 == 0:  # Save every 30th frame
#             frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             frame_list.append(frame_rgb)
        
#         # Process when we have 12 frames
#         if len(frame_list) == 12:
#             # Transform frames
#             frame_transform = []
#             for img in frame_list:
#                 img = Image.fromarray(img).convert('RGB')
#                 if transform:
#                     transformed = transform([img])
#                     if isinstance(transformed, list):
#                         img = transformed[0]
#                     else:
#                         img = transformed 
#                 frame_transform.append(img)
            
#             # Load labels & prompts
#             dummy_dataset = Action_DATASETS(config.data.val_list, config.data.label_list, 
#                                             num_segments=config.data.num_segments, image_tmpl=config.data.image_tmpl,
#                                             transform=transform, random_shift=False, test_mode=True)
#             classes, num_text_aug, _ = text_prompt(dummy_dataset)
#             text_inputs = classes.to(device)
#             text_features = model.encode_text(text_inputs)
#             video_tensor = load_video_frames(args.output_dir, config.data.image_tmpl, config.data.num_segments, transform)

#             # Predict
#             results = predict_single_video(video_tensor, model, fusion_model, text_features, classes, device, num_text_aug)
#             print(results)
#             frame_list = []
            
#             print("\n--- Prediction Result ---")
#             for label, confidence in results:
#                 print(f"Predicted Action = {label}, Confidence = {confidence:.2f}")
#                 label = str(label)
#                 label = label.split("'")
#                 print(label)
#                 query = "Frames which depict " + str(label[1]) if len(label) > 1 else "Frames which depict " + str(label[0])
                
#                 if len(label) > 1 and label[1].lower().strip() != "normalvideos":
#                     print(f"[INFO] Processing subset selection for query: {query}")
#                     # FIXED: Pass model, preprocess function, and device to qsubset
#                     qsubset(global_frame_list, query, model, preprocess_func, device)
                    
#                     print(f"[INFO] Triggering SAM2 demo for label: {label[1] if len(label) > 1 else label[0]}")
#                     try:
#                         print(os.path.basename(args.video_path))
                        
#                         response = requests.post(args.sam2_url, json={
#                             "video_path": os.path.basename(args.video_path), 
#                             "init_frame": i
#                         })
                        
#                         if response.status_code == 202:
#                             print(f"[INFO] SAM2 Response: {response.status_code} - {response.text}")
#                             print("[INFO] Stopping ActionCLIP inference as SAM2 initialization is confirmed.")
#                             cap.release()
#                             return  # Stop inference
#                         else:
#                             print(f"[WARN] SAM2 initialization failed: {response.status_code} - {response.text}")
                
#                     except Exception as e:
#                         print(f"[ERROR] Failed to trigger SAM2 demo: {e}")
#                     return

#     cap.release()


# if __name__ == '__main__':
#     main()
















import os
import cv2
import requests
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


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
#     parser.add_argument('--video_path', type=str, required=True, help='Path to input video')
#     parser.add_argument('--output_dir', type=str, default='./frames', help='Directory to save extracted frames')
#     args = parser.parse_args()

#     # Load config
#     with open(args.config, 'r') as f:
#         config = yaml.safe_load(f)
#     config = DotMap(config)

#     # Setup device
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#     # Load CLIP model
#     model, clip_state_dict = clip.load(config.network.arch, device=device, jit=False, 
#                                        tsm=config.network.tsm, T=config.data.num_segments,
#                                        dropout=config.network.drop_out, emb_dropout=config.network.emb_dropout)

#     fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, config.data.num_segments)
#     print(model)
#     model_text = TextCLIP(model)
#     model_image = ImageCLIP(model)

#     model_text = torch.nn.DataParallel(model_text).to(device)
#     model_image = torch.nn.DataParallel(model_image).to(device)
#     fusion_model = torch.nn.DataParallel(fusion_model).to(device)

#     model_text.float()
#     model_image.float()

#     # Load pretrained weights
#     if config.pretrain and os.path.isfile(config.pretrain):
#         print(f"[INFO] Loading checkpoint: {config.pretrain}")
#         checkpoint = torch.load(config.pretrain, map_location=device)
#         model.load_state_dict(checkpoint['model_state_dict'])
#         fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
#         del checkpoint
#     else:
#         print(f"[WARN] No checkpoint found at {config.pretrain}")

#     # Extract frames
#     extract_uniform_frames(args.video_path, args.output_dir, num_segments=config.data.num_segments,
#                            image_tmpl=config.data.image_tmpl)

#     # Build transform
#     transform = get_augmentation(False, config)

#     # Load frames
#     video_tensor = load_video_frames(args.output_dir, config.data.image_tmpl, config.data.num_segments, transform)

#     # Load labels & prompts
#     dummy_dataset = Action_DATASETS(config.data.val_list, config.data.label_list, 
#                                     num_segments=config.data.num_segments, image_tmpl=config.data.image_tmpl,
#                                     transform=transform, random_shift=False, test_mode=True)
#     classes, num_text_aug, _ = text_prompt(dummy_dataset)
#     text_inputs = classes.to(device)
#     text_features = model.encode_text(text_inputs)

#     # Predict
#     print(video_tensor)
#     results = predict_single_video(video_tensor, model, fusion_model, text_features, classes, device, num_text_aug)

#     print("\n--- Prediction Result ---")
#     for label, confidence in results:
#         print(f"Predicted Action = {label}, Confidence = {confidence:.2f}")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
    parser.add_argument('--video_path', type=str, required=True, help='Path to input video')
    parser.add_argument('--output_dir', type=str, default='./frames', help='Directory to save extracted frames')

    parser.add_argument('--sam2_url', type=str, default='http://127.0.0.1:5000/process', help='URL to trigger SAM2 demo')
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
    # print(model)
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
    transform = get_augmentation(False, config)
    # # Extract frames
    # extract_uniform_frames(args.video_path, args.output_dir, num_segments=config.data.num_segments,
    #                        image_tmpl=config.data.image_tmpl)
    
    # cap = cv2.VideoCapture(video_path)
    # total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # if total_frames < num_segments:
    #     raise ValueError(f"Video has only {total_frames} frames, less than required {num_segments}.")

    # frame_indices = np.linspace(0, total_frames - 1, num_segments, dtype=int)
    cap = cv2.VideoCapture(args.video_path)
    i = 0
    frame_list = []
    global_frame_list = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        global_frame_list.append(frame)
        i+=1
        # print(i)
        # saved = 0
        if i % 30 == 0:  # Save every 10th frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            frame_list.append(frame_rgb)
        

    # Load frames
        # if len(frame_list) == 12:
        #     # print("//12")
        #     # video_tensor = load_video_frames(torch.stack(frame_list), config.data.image_tmpl, config.data.num_segments, transform)
        #     # Load labels & prompts
        #     frame_transform = []
        #     for img in frame_list:
        #         img = Image.fromarray(img).convert('RGB')
        #         if transform:
        #             transformed = transform([img])
        #             if isinstance(transformed, list):
        #                 img = transformed[0]
        #             else:
        #                 img = transformed 
        #         frame_transform.append(img)
            dummy_dataset = Action_DATASETS(config.data.val_list, config.data.label_list, 
                                            num_segments=config.data.num_segments, image_tmpl=config.data.image_tmpl,
                                            transform=transform, random_shift=False, test_mode=True)
            classes, num_text_aug, _ = text_prompt(dummy_dataset)
            text_inputs = classes.to(device)
            text_features = model.encode_text(text_inputs)
        #     # Predict
        #     # print(frame_transform)
            video_tensor=load_video_frames(args.output_dir, config.data.image_tmpl, config.data.num_segments, transform)
            results = predict_single_video(video_tensor, model, fusion_model, text_features, classes, device, num_text_aug)
            print(results)
            frame_list = []
            print("\n--- Prediction Result ---")
            for label, confidence in results:
                print(f"Predicted Action = {label}, Confidence = {confidence:.2f}")
                label = str(label)
                label = label.split("'")
                print(label)
                query = "Frames which depict" + str(label)
                if label[1].lower() != " normalvideos ":
                    # qsubset(global_frame_list,query)
                    print(f"[INFO] Triggering SAM2 demo for label: {label}")
                    try:
                        print(os.path.basename(args.video_path))
                        
                        response = requests.post(args.sam2_url, json={"video_path": os.path.basename(args.video_path), "init_frame": i})
                        
                        if response.status_code == 202:
                            print(f"[INFO] SAM2 Response: {response.status_code} - {response.text}")
                            print("[INFO] Stopping ActionCLIP inference as SAM2 initialization is confirmed.")
                            cap.release()
                            return  # Stop inference
                        else:
                            print(f"[WARN] SAM2 initialization failed: {response.status_code} - {response.text}")
                
                    except Exception as e:
                        print(f"[ERROR] Failed to trigger SAM2 demo: {e}")
                    return

    cap.release()





if __name__ == '__main__':
    main()

