# import os
# import torch
# import torch.nn as nn
# from datasets import Action_DATASETS
# from torch.utils.data import DataLoader
# from tqdm import tqdm
# import argparse
# import yaml
# from dotmap import DotMap
# import clip
# from modules.Visual_Prompt import visual_prompt
# from utils.Text_Prompt import text_prompt
# from utils.Augmentation import get_augmentation
# import torch.nn.functional as F
# from PIL import Image
# import numpy as np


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


# def extract_video_embeddings(model_image, fusion_model, data_loader, device, config):
#     """Extract video embeddings"""
#     model_image.eval()
#     fusion_model.eval()
    
#     video_embeddings = []
    
#     print("Extracting video embeddings...")
#     with torch.no_grad():
#         for images, list_id in tqdm(data_loader):
#             images = images.view((-1, config.data.num_segments, 3) + images.size()[-2:])
#             b, t, c, h, w = images.size()
#             images = images.to(device).view(-1, c, h, w)
            
#             image_embedding = model_image(images)
#             image_embedding = image_embedding.view(b, t, -1)
#             image_embedding = fusion_model(image_embedding)
            
#             video_embeddings.append(image_embedding.cpu())
    
#     video_embeddings = torch.cat(video_embeddings, dim=0)
#     print(f"Extracted {len(video_embeddings)} video embeddings")
    
#     return video_embeddings


# def extract_query_embedding(model_text, query_text, device):
#     """Extract text embedding for query"""
#     model_text.eval()
    
#     print(f"Processing query: '{query_text}'")
#     text_tokens = clip.tokenize([query_text]).to(device)
    
#     with torch.no_grad():
#         text_embedding = model_text(text_tokens)
    
#     return text_embedding.cpu()


# def find_most_similar(video_embeddings, query_embedding):
#     """Find most similar video to query using cosine similarity"""
#     # Normalize embeddings
#     video_embeddings_norm = F.normalize(video_embeddings, dim=1)
#     query_embedding_norm = F.normalize(query_embedding, dim=1)
    
#     # Compute cosine similarities
#     similarities = torch.mm(query_embedding_norm, video_embeddings_norm.T).squeeze()
    
#     # Get index of most similar video
#     best_idx = similarities.argmax().item()
#     best_similarity = similarities[best_idx].item()
    
#     return best_idx, best_similarity


# def main():
#     parser = argparse.ArgumentParser(description='Find Most Matching Video Clip')
#     parser.add_argument('--config', '-cfg', required=True)
#     parser.add_argument('--checkpoint', required=True)
#     parser.add_argument('--query', type=str, required=True)
#     parser.add_argument('--use_train_data', action='store_true')
#     parser.add_argument('--batch_size', type=int, default=None)
#     parser.add_argument('--output_dir', default='./retrieved_clip', 
#                        help='Directory to save the matching clip')
    
#     args = parser.parse_args()
    
#     # Load config
#     with open(args.config, 'r') as f:
#         config = yaml.load(f, Loader=yaml.FullLoader)
#     config = DotMap(config)
    
#     if args.batch_size:
#         config.data.batch_size = args.batch_size
    
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     print(f"Using device: {device}")
    
#     # Load CLIP model
#     print(f"Loading CLIP model: {config.network.arch}")
#     model, clip_state_dict = clip.load(
#         config.network.arch, device=device, jit=False,
#         tsm=config.network.tsm, T=config.data.num_segments,
#         dropout=config.network.drop_out, 
#         emb_dropout=config.network.emb_dropout,
#         pretrain=config.network.init, 
#         joint=config.network.joint
#     )
    
#     # Initialize models
#     fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, 
#                                 config.data.num_segments)
#     model_text = TextCLIP(model)
#     model_image = ImageCLIP(model)
    
#     model_text = torch.nn.DataParallel(model_text).cuda()
#     model_image = torch.nn.DataParallel(model_image).cuda()
#     fusion_model = torch.nn.DataParallel(fusion_model).cuda()
    
#     # Load checkpoint
#     print(f"Loading checkpoint: {args.checkpoint}")
#     checkpoint = torch.load(args.checkpoint)
#     model.load_state_dict(checkpoint['model_state_dict'])
#     fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
    
#     if device != "cpu":
#         clip.model.convert_weights(model_text)
#         clip.model.convert_weights(model_image)
    
#     # Prepare dataset
#     print("Preparing dataset...")
#     transform = get_augmentation(False, config)
#     data_list = config.data.train_list if args.use_train_data else config.data.val_list
    
#     dataset = Action_DATASETS(
#         data_list, config.data.label_list, 
#         random_shift=False, 
#         num_segments=config.data.num_segments,
#         image_tmpl=config.data.image_tmpl, 
#         transform=transform
#     )
    
#     data_loader = DataLoader(
#         dataset, 
#         batch_size=config.data.batch_size,
#         num_workers=config.data.workers, 
#         shuffle=False,
#         pin_memory=True, 
#         drop_last=False
#     )
    
#     classes, num_text_aug, text_dict = text_prompt(dataset)
#     print(f"Loaded dataset: {len(dataset)} videos, {len(classes)} classes")
    
#     # Extract video embeddings
#     video_embeddings = extract_video_embeddings(
#         model_image, fusion_model, data_loader, device, config
#     )
    
#     # Extract query embedding
#     query_embedding = extract_query_embedding(model_text, args.query, device)
    
#     # Find most similar video
#     best_idx, similarity = find_most_similar(video_embeddings, query_embedding)
    
#     # Get the actual clip
#     images, label = dataset[best_idx]
#     class_name = classes[label]
    
#     # Get video name from dataset (VideoRecord object)
#     video_record = dataset.video_list[best_idx]
#     video_path = video_record.path  # Get path from VideoRecord
#     video_name = video_path.split('/')[-1]  # Extract filename from path
#     video_name_clean = os.path.splitext(video_name)[0]  # Remove extension
    
#     print("\n" + "="*80)
#     print("RESULT")
#     print("="*80)
#     print(f"Query: '{args.query}'")
#     print(f"Best matching video: {video_name}")
#     print(f"Video index: {best_idx}")
#     print(f"Similarity score: {similarity:.4f}")
#     print(f"Video class: {class_name}")
#     print("="*80)
    
#     # Save the matching clip as images
#     os.makedirs(args.output_dir, exist_ok=True)
    
#     # Convert tensor to images and save each frame
#     if isinstance(images, torch.Tensor):
#         print(f"\nImage tensor shape: {images.shape}")
        
#         # Handle different tensor shapes
#         if images.dim() == 3:
#             # Shape is (T*C, H, W) - need to reshape to (T, C, H, W)
#             total_channels, h, w = images.shape
#             num_frames = config.data.num_segments
#             c = 3  # RGB channels
            
#             # Reshape to (T, C, H, W)
#             images = images.view(num_frames, c, h, w)
#             print(f"Reshaped to: {images.shape}")
            
#         if images.dim() == 4:
#             # Now we have (T, C, H, W) or (C, T, H, W)
#             if images.shape[1] == 3:  # (T, C, H, W)
#                 num_frames = images.shape[0]
#             elif images.shape[0] == 3:  # (C, T, H, W)
#                 num_frames = images.shape[1]
#                 images = images.permute(1, 0, 2, 3)  # Convert to (T, C, H, W)
#             else:
#                 num_frames = images.shape[0]
            
#             print(f"Saving {num_frames} frames...")
#             for frame_idx in range(num_frames):
#                 # Extract frame (T, C, H, W)
#                 frame = images[frame_idx]  # Shape: (C, H, W)
                
#                 # Convert to numpy and transpose to (H, W, C)
#                 frame_np = frame.numpy().transpose(1, 2, 0)
                
#                 # Denormalize if needed (assuming ImageNet normalization)
#                 mean = np.array([0.485, 0.456, 0.406])
#                 std = np.array([0.229, 0.224, 0.225])
#                 frame_np = frame_np * std + mean
#                 frame_np = np.clip(frame_np * 255, 0, 255).astype(np.uint8)
                
#                 # Save as image
#                 img = Image.fromarray(frame_np)
#                 output_path = os.path.join(args.output_dir, f'{video_name_clean}_frame_{frame_idx:03d}.jpg')
#                 img.save(output_path)
            
#             print(f"Frames saved to: {args.output_dir}")
#         else:
#             print(f"Unexpected image tensor shape: {images.shape}")
    
#     # Save metadata as text file
#     metadata_path = os.path.join(args.output_dir, f'{video_name_clean}_metadata.txt')
#     with open(metadata_path, 'w') as f:
#         f.write(f"Query: {args.query}\n")
#         f.write(f"Video Name: {video_name}\n")
#         f.write(f"Video Index: {best_idx}\n")
#         f.write(f"Similarity Score: {similarity:.4f}\n")
#         f.write(f"Class: {class_name}\n")
    
#     print(f"Metadata saved to: {metadata_path}")
#     print("="*80)
    
#     return images, label, best_idx, similarity, video_name


# if __name__ == '__main__':
#     main()


















# import os
# import torch
# import torch.nn as nn
# from datasets import Action_DATASETS
# from torch.utils.data import DataLoader
# from tqdm import tqdm
# import argparse
# import yaml
# from dotmap import DotMap
# import clip
# from modules.Visual_Prompt import visual_prompt
# from utils.Text_Prompt import text_prompt
# from utils.Augmentation import get_augmentation
# import torch.nn.functional as F
# from PIL import Image
# import numpy as np
# from submodlib import FacilityLocationFunction, DisparityMinFunction
# from submodlib import GraphCutFunction, LogDeterminantFunction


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


# def extract_frame_embeddings(model_image, images, device, config):
#     """Extract embeddings for individual frames"""
#     model_image.eval()
    
#     images = images.view((-1, config.data.num_segments, 3) + images.size()[-2:])
#     b, t, c, h, w = images.size()
#     images = images.to(device).view(-1, c, h, w)
    
#     with torch.no_grad():
#         frame_embeddings = model_image(images)
#         frame_embeddings = frame_embeddings.view(b, t, -1)
    
#     return frame_embeddings


# def extract_video_embeddings(model_image, fusion_model, data_loader, device, config):
#     """Extract video embeddings"""
#     model_image.eval()
#     fusion_model.eval()
    
#     video_embeddings = []
    
#     print("Extracting video embeddings...")
#     with torch.no_grad():
#         for images, list_id in tqdm(data_loader):
#             images = images.view((-1, config.data.num_segments, 3) + images.size()[-2:])
#             b, t, c, h, w = images.size()
#             images = images.to(device).view(-1, c, h, w)
            
#             image_embedding = model_image(images)
#             image_embedding = image_embedding.view(b, t, -1)
#             image_embedding = fusion_model(image_embedding)
            
#             video_embeddings.append(image_embedding.cpu())
    
#     video_embeddings = torch.cat(video_embeddings, dim=0)
#     print(f"Extracted {len(video_embeddings)} video embeddings")
    
#     return video_embeddings


# def extract_query_embedding(model_text, query_text, device):
#     """Extract text embedding for query"""
#     model_text.eval()
    
#     print(f"Processing query: '{query_text}'")
#     text_tokens = clip.tokenize([query_text]).to(device)
    
#     with torch.no_grad():
#         text_embedding = model_text(text_tokens)
    
#     return text_embedding.cpu()


# def find_most_similar(video_embeddings, query_embedding):
#     """Find most similar video to query using cosine similarity"""
#     # Normalize embeddings
#     video_embeddings_norm = F.normalize(video_embeddings, dim=1)
#     query_embedding_norm = F.normalize(query_embedding, dim=1)
    
#     # Compute cosine similarities
#     similarities = torch.mm(query_embedding_norm, video_embeddings_norm.T).squeeze()
    
#     # Get index of most similar video
#     best_idx = similarities.argmax().item()
#     best_similarity = similarities[best_idx].item()
    
#     return best_idx, best_similarity


# def compute_similarity_matrix(embeddings):
#     """Compute cosine similarity matrix for embeddings"""
#     embeddings_norm = F.normalize(embeddings, dim=1)
#     similarity_matrix = torch.mm(embeddings_norm, embeddings_norm.T)
#     return similarity_matrix.numpy()


# def compute_query_relevance(frame_embeddings, query_embedding):
#     """Compute relevance scores between frames and query"""
#     frame_embeddings_norm = F.normalize(frame_embeddings, dim=1)
#     query_embedding_norm = F.normalize(query_embedding, dim=1)
    
#     relevance_scores = torch.mm(frame_embeddings_norm, query_embedding_norm.T).squeeze()
#     return relevance_scores.numpy()


# def select_representative_frames_submodular(frame_embeddings, query_embedding, 
#                                            num_frames_to_select, method='facility_location'):
#     """
#     Use submodular optimization to select most representative frames
    
#     Args:
#         frame_embeddings: Tensor of shape (num_frames, embedding_dim)
#         query_embedding: Tensor of shape (1, embedding_dim)
#         num_frames_to_select: Number of frames to select
#         method: Submodular function to use
#             - 'facility_location': Facility Location (good for coverage + query relevance)
#             - 'graph_cut': Graph Cut (good for query-focused selection)
#             - 'disparity_min': Disparity Min (good for diversity)
#             - 'log_determinant': Log Determinant (good for diversity + relevance)
    
#     Returns:
#         selected_indices: List of selected frame indices
#         scores: Scores for each selected frame
#     """
#     num_frames = frame_embeddings.shape[0]
#     num_frames_to_select = min(num_frames_to_select, num_frames)
    
#     # Compute similarity matrix between frames
#     similarity_matrix = compute_similarity_matrix(frame_embeddings)
    
#     # Compute query relevance for each frame
#     query_relevance = compute_query_relevance(frame_embeddings, query_embedding)
    
#     print(f"\nUsing submodular function: {method}")
#     print(f"Selecting {num_frames_to_select} frames from {num_frames} total frames")
    
#     if method == 'facility_location':
#         # Facility Location: Balances coverage and query relevance
#         # Good for selecting frames that represent the video well while being relevant to query
#         obj_func = FacilityLocationFunction(
#             n=num_frames,
#             sijs=similarity_matrix,
#             separate_rep=False,
#             mode='dense'
#         )
        
#     elif method == 'graph_cut':
#         # Graph Cut: Focuses on query relevance while maintaining diversity
#         # lambdaVal controls trade-off between relevance and diversity
#         obj_func = GraphCutFunction(
#             n=num_frames,
#             mode='dense',
#             sijs=similarity_matrix,
#             query=query_relevance,
#             queryMode='dense',
#             lambdaVal=0.5  # Balance between relevance (1.0) and diversity (0.0)
#         )
        
#     elif method == 'disparity_min':
#         # Disparity Min: Maximizes diversity among selected frames
#         # Good when you want varied perspectives
#         obj_func = DisparityMinFunction(
#             n=num_frames,
#             sijs=similarity_matrix,
#             mode='dense'
#         )
        
#     elif method == 'log_determinant':
#         # Log Determinant: Balances diversity and relevance
#         # lambdaVal controls query relevance importance
#         obj_func = LogDeterminantFunction(
#             n=num_frames,
#             sijs=similarity_matrix,
#             lambdaVal=1.0,  # Weight for query relevance
#             query=query_relevance,
#             queryMode='dense',
#             mode='dense'
#         )
        
#     else:
#         raise ValueError(f"Unknown method: {method}")
    
#     # Perform greedy selection
#     greedyList = obj_func.maximize(
#         budget=num_frames_to_select,
#         optimizer='LazyGreedy',
#         stopIfZeroGain=False,
#         stopIfNegativeGain=False,
#         verbose=False
#     )
    
#     # Extract selected indices and their gains
#     selected_indices = [x[0] for x in greedyList]
#     gains = [x[1] for x in greedyList]
    
#     print(f"Selected frame indices: {selected_indices}")
#     print(f"Submodular gains: {[f'{g:.4f}' for g in gains]}")
    
#     # Also get query relevance scores for selected frames
#     selected_relevance = query_relevance[selected_indices]
    
#     return selected_indices, selected_relevance


# def main():
#     parser = argparse.ArgumentParser(description='Find Most Matching Video Clip with Submodular Selection')
#     parser.add_argument('--config', '-cfg', required=True)
#     parser.add_argument('--checkpoint', required=True)
#     parser.add_argument('--query', type=str, required=True)
#     parser.add_argument('--use_train_data', action='store_true')
#     parser.add_argument('--batch_size', type=int, default=None)
#     parser.add_argument('--output_dir', default='./retrieved_clip', 
#                        help='Directory to save the matching clip')
#     parser.add_argument('--num_frames_to_extract', type=int, default=16,
#                        help='Number of frames to extract using submodular selection')
#     parser.add_argument('--submodular_method', type=str, default='facility_location',
#                        choices=['facility_location', 'graph_cut', 'disparity_min', 'log_determinant'],
#                        help='Submodular function to use for frame selection')
    
#     args = parser.parse_args()
    
#     # Load config
#     with open(args.config, 'r') as f:
#         config = yaml.load(f, Loader=yaml.FullLoader)
#     config = DotMap(config)
    
#     if args.batch_size:
#         config.data.batch_size = args.batch_size
    
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     print(f"Using device: {device}")
    
#     # Load CLIP model
#     print(f"Loading CLIP model: {config.network.arch}")
#     model, clip_state_dict = clip.load(
#         config.network.arch, device=device, jit=False,
#         tsm=config.network.tsm, T=config.data.num_segments,
#         dropout=config.network.drop_out, 
#         emb_dropout=config.network.emb_dropout,
#         pretrain=config.network.init, 
#         joint=config.network.joint
#     )
    
#     # Initialize models
#     fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, 
#                                 config.data.num_segments)
#     model_text = TextCLIP(model)
#     model_image = ImageCLIP(model)
    
#     model_text = torch.nn.DataParallel(model_text).cuda()
#     model_image = torch.nn.DataParallel(model_image).cuda()
#     fusion_model = torch.nn.DataParallel(fusion_model).cuda()
    
#     # Load checkpoint
#     print(f"Loading checkpoint: {args.checkpoint}")
#     checkpoint = torch.load(args.checkpoint)
#     model.load_state_dict(checkpoint['model_state_dict'])
#     fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
    
#     if device != "cpu":
#         clip.model.convert_weights(model_text)
#         clip.model.convert_weights(model_image)
    
#     # Prepare dataset
#     print("Preparing dataset...")
#     transform = get_augmentation(False, config)
#     data_list = config.data.train_list if args.use_train_data else config.data.val_list
    
#     dataset = Action_DATASETS(
#         data_list, config.data.label_list, 
#         random_shift=False, 
#         num_segments=config.data.num_segments,
#         image_tmpl=config.data.image_tmpl, 
#         transform=transform
#     )
    
#     data_loader = DataLoader(
#         dataset, 
#         batch_size=config.data.batch_size,
#         num_workers=config.data.workers, 
#         shuffle=False,
#         pin_memory=True, 
#         drop_last=False
#     )
    
#     classes, num_text_aug, text_dict = text_prompt(dataset)
#     print(f"Loaded dataset: {len(dataset)} videos, {len(classes)} classes")
    
#     # Extract video embeddings
#     video_embeddings = extract_video_embeddings(
#         model_image, fusion_model, data_loader, device, config
#     )
    
#     # Extract query embedding
#     query_embedding = extract_query_embedding(model_text, args.query, device)
    
#     # Find most similar video
#     best_idx, similarity = find_most_similar(video_embeddings, query_embedding)
    
#     # Get the actual clip
#     images, label = dataset[best_idx]
#     class_name = classes[label]
    
#     # Get video name from dataset
#     video_record = dataset.video_list[best_idx]
#     video_path = video_record.path
#     video_name = video_path.split('/')[-1]
#     video_name_clean = os.path.splitext(video_name)[0]
    
#     print("\n" + "="*80)
#     print("STEP 1: BEST MATCHING VIDEO")
#     print("="*80)
#     print(f"Query: '{args.query}'")
#     print(f"Best matching video: {video_name}")
#     print(f"Video index: {best_idx}")
#     print(f"Similarity score: {similarity:.4f}")
#     print(f"Video class: {class_name}")
#     print("="*80)
    
#     # Extract frame-level embeddings for the best matching video
#     print("\n" + "="*80)
#     print("STEP 2: EXTRACTING FRAME EMBEDDINGS")
#     print("="*80)
#     frame_embeddings = extract_frame_embeddings(
#         model_image, images.unsqueeze(0), device, config
#     )
#     frame_embeddings = frame_embeddings.squeeze(0)  # Remove batch dimension
#     print(f"Extracted embeddings for {frame_embeddings.shape[0]} frames")
    
#     # Use submodular optimization to select most relevant frames
#     print("\n" + "="*80)
#     print("STEP 3: SUBMODULAR FRAME SELECTION")
#     print("="*80)
#     selected_indices, relevance_scores = select_representative_frames_submodular(
#         frame_embeddings, 
#         query_embedding,
#         num_frames_to_select=args.num_frames_to_extract,
#         method=args.submodular_method
#     )
    
#     # Sort selected indices for temporal ordering
#     sorted_selected = sorted(enumerate(selected_indices), key=lambda x: x[1])
#     selected_indices_ordered = [idx for idx, _ in sorted_selected]
#     relevance_scores_ordered = [relevance_scores[i] for i, _ in sorted_selected]
    
#     print(f"\nSelected frames (temporally ordered): {[selected_indices[i] for i in selected_indices_ordered]}")
#     print(f"Query relevance scores: {[f'{relevance_scores_ordered[i]:.4f}' for i in range(len(relevance_scores_ordered))]}")
    
#     # Save the selected frames
#     os.makedirs(args.output_dir, exist_ok=True)
    
#     print("\n" + "="*80)
#     print("STEP 4: SAVING SELECTED FRAMES")
#     print("="*80)
    
#     if isinstance(images, torch.Tensor):
#         print(f"Image tensor shape: {images.shape}")
        
#         # Handle different tensor shapes
#         if images.dim() == 3:
#             total_channels, h, w = images.shape
#             num_frames = config.data.num_segments
#             c = 3
#             images = images.view(num_frames, c, h, w)
#             print(f"Reshaped to: {images.shape}")
            
#         if images.dim() == 4:
#             if images.shape[1] == 3:
#                 num_frames = images.shape[0]
#             elif images.shape[0] == 3:
#                 num_frames = images.shape[1]
#                 images = images.permute(1, 0, 2, 3)
#             else:
#                 num_frames = images.shape[0]
            
#             print(f"Saving {len(selected_indices)} selected frames...")
#             for save_idx, frame_idx in enumerate(selected_indices):
#                 frame = images[frame_idx]
                
#                 frame_np = frame.numpy().transpose(1, 2, 0)
                
#                 # Denormalize
#                 mean = np.array([0.485, 0.456, 0.406])
#                 std = np.array([0.229, 0.224, 0.225])
#                 frame_np = frame_np * std + mean
#                 frame_np = np.clip(frame_np * 255, 0, 255).astype(np.uint8)
                
#                 # Save with relevance score in filename
#                 img = Image.fromarray(frame_np)
#                 output_path = os.path.join(
#                     args.output_dir, 
#                     f'{video_name_clean}_selected_{save_idx:03d}_frame_{frame_idx:03d}_rel_{relevance_scores[save_idx]:.3f}.jpg'
#                 )
#                 img.save(output_path)
            
#             print(f"Selected frames saved to: {args.output_dir}")
#         else:
#             print(f"Unexpected image tensor shape: {images.shape}")
    
#     # Save metadata
#     metadata_path = os.path.join(args.output_dir, f'{video_name_clean}_metadata.txt')
#     with open(metadata_path, 'w') as f:
#         f.write(f"Query: {args.query}\n")
#         f.write(f"Video Name: {video_name}\n")
#         f.write(f"Video Index: {best_idx}\n")
#         f.write(f"Video Similarity Score: {similarity:.4f}\n")
#         f.write(f"Class: {class_name}\n")
#         f.write(f"Submodular Method: {args.submodular_method}\n")
#         f.write(f"Total Frames in Video: {num_frames}\n")
#         f.write(f"Number of Selected Frames: {len(selected_indices)}\n\n")
#         f.write("Selected Frame Details:\n")
#         for i, frame_idx in enumerate(selected_indices):
#             f.write(f"  Frame {frame_idx}: Relevance Score = {relevance_scores[i]:.4f}\n")
    
#     print(f"Metadata saved to: {metadata_path}")
#     print("="*80)
#     print("\nDone!")
    
#     return selected_indices, relevance_scores, video_name


# if __name__ == '__main__':
#     main()




















# import os
# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# from tqdm import tqdm
# import argparse
# import yaml
# from dotmap import DotMap
# import clip
# from modules.Visual_Prompt import visual_prompt
# from utils.Text_Prompt import text_prompt
# from utils.Augmentation import get_augmentation
# import torch.nn.functional as F
# from PIL import Image
# import numpy as np
# from submodlib import FacilityLocationFunction, DisparityMinFunction
# from submodlib import GraphCutFunction, LogDeterminantFunction


# class VideoRecord(object):
#     def __init__(self, row):
#         self._data = row

#     @property
#     def path(self):
#         return self._data[0]

#     @property
#     def num_frames(self):
#         return int(self._data[1])

#     @property
#     def label(self):
#         return int(self._data[2])


# class SegmentedVideoDataset(Dataset):
#     """
#     Dataset that loads entire videos and divides them into overlapping segments
#     Each segment contains num_segments frames
#     """
#     def __init__(self, list_file, label_file, num_segments=16, 
#                  overlap=0.5, image_tmpl='frame_{:04d}.jpg', 
#                  transform=None, index_bias=1):
#         self.list_file = list_file
#         self.label_file = label_file
#         self.num_segments = num_segments
#         self.overlap = overlap  # Overlap ratio between segments (0-1)
#         self.image_tmpl = image_tmpl
#         self.transform = transform
#         self.index_bias = index_bias
        
#         self._parse_list()
        
#     def _parse_list(self):
#         # Read video list
#         with open(self.list_file, 'r') as f:
#             lines = f.readlines()
        
#         self.video_list = [VideoRecord(line.strip().split()) for line in lines]
        
#         # Read labels
#         import pandas as pd
#         label_df = pd.read_csv(self.label_file)
#         self.label_dict = dict(zip(label_df.iloc[:, 0], label_df.iloc[:, 1]))
#         self.class_names = list(self.label_dict.values())
        
#     def _load_image(self, directory, idx):
#         try:
#             img_path = os.path.join(directory, self.image_tmpl.format(idx))
#             return Image.open(img_path).convert('RGB')
#         except Exception as e:
#             print(f"Error loading image {img_path}: {e}")
#             return Image.new('RGB', (224, 224), color='black')
    
#     def _get_segments(self, num_frames):
#         """
#         Divide video into overlapping segments
#         Returns list of (start_frame, end_frame) tuples
#         """
#         if num_frames <= self.num_segments:
#             # If video is shorter than segment length, use entire video
#             return [(1, num_frames)]
        
#         segments = []
#         stride = int(self.num_segments * (1 - self.overlap))
#         stride = max(1, stride)  # Ensure stride is at least 1
        
#         start = 1
#         while start + self.num_segments <= num_frames + 1:
#             end = start + self.num_segments - 1
#             segments.append((start, end))
#             start += stride
        
#         # Add final segment if needed
#         if segments[-1][1] < num_frames:
#             segments.append((num_frames - self.num_segments + 1, num_frames))
        
#         return segments
    
#     def _sample_frames_from_segment(self, start_frame, end_frame):
#         """
#         Sample num_segments frames uniformly from the segment
#         """
#         segment_length = end_frame - start_frame + 1
        
#         if segment_length >= self.num_segments:
#             # Uniform sampling
#             indices = np.linspace(start_frame, end_frame, self.num_segments, dtype=int)
#         else:
#             # Repeat frames if segment is shorter
#             indices = np.linspace(start_frame, end_frame, segment_length, dtype=int)
#             indices = np.pad(indices, (0, self.num_segments - segment_length), 
#                            mode='edge')
        
#         return indices
    
#     def __getitem__(self, index):
#         record = self.video_list[index]
        
#         # Get all segments for this video
#         segments = self._get_segments(record.num_frames)
        
#         # Load frames for each segment
#         all_segment_images = []
#         segment_info = []
        
#         for seg_idx, (start_frame, end_frame) in enumerate(segments):
#             # Sample frames from this segment
#             frame_indices = self._sample_frames_from_segment(start_frame, end_frame)
            
#             # Load images
#             segment_images = []
#             for frame_idx in frame_indices:
#                 img = self._load_image(record.path, frame_idx + self.index_bias)
#                 segment_images.append(img)
            
#             # Apply transforms
#             if self.transform:
#                 segment_images = [self.transform(img) for img in segment_images]
#                 segment_tensor = torch.stack(segment_images, dim=0)
#             else:
#                 segment_tensor = torch.stack([torch.from_numpy(np.array(img)) 
#                                             for img in segment_images], dim=0)
            
#             all_segment_images.append(segment_tensor)
#             segment_info.append({
#                 'start_frame': start_frame,
#                 'end_frame': end_frame,
#                 'frame_indices': frame_indices.tolist()
#             })
        
#         # Stack all segments: (num_segments_in_video, num_frames_per_segment, C, H, W)
#         all_segment_images = torch.stack(all_segment_images, dim=0)
        
#         return {
#             'segments': all_segment_images,
#             'label': record.label,
#             'num_segments': len(segments),
#             'segment_info': segment_info,
#             'video_path': record.path,
#             'video_name': record.path.split('/')[-1]
#         }
    
#     def __len__(self):
#         return len(self.video_list)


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


# def collate_fn(batch):
#     """Custom collate function to handle variable number of segments per video"""
#     return batch


# def extract_segment_embeddings(model_image, fusion_model, segments, device, config):
#     """
#     Extract embeddings for all segments in a video
#     segments: (num_segments_in_video, num_frames_per_segment, C, H, W)
#     Returns: (num_segments_in_video, embedding_dim)
#     """
#     model_image.eval()
#     fusion_model.eval()
    
#     num_segments_in_video = segments.shape[0]
#     segment_embeddings = []
    
#     with torch.no_grad():
#         for seg_idx in range(num_segments_in_video):
#             # Get one segment: (num_frames_per_segment, C, H, W)
#             segment = segments[seg_idx]
            
#             # Reshape for processing: (num_frames_per_segment, C, H, W)
#             segment = segment.to(device)
            
#             # Extract frame embeddings
#             frame_embeddings = model_image(segment)  # (num_frames, embedding_dim)
            
#             # Add batch dimension for fusion model
#             frame_embeddings = frame_embeddings.unsqueeze(0)  # (1, num_frames, embedding_dim)
            
#             # Fuse frames into segment embedding using visual prompt
#             segment_embedding = fusion_model(frame_embeddings)  # (1, embedding_dim)
            
#             segment_embeddings.append(segment_embedding.cpu())
    
#     # Stack all segment embeddings
#     segment_embeddings = torch.cat(segment_embeddings, dim=0)  # (num_segments_in_video, embedding_dim)
    
#     return segment_embeddings


# def extract_query_embedding(model_text, query_text, device):
#     """Extract text embedding for query"""
#     model_text.eval()
    
#     print(f"Processing query: '{query_text}'")
#     text_tokens = clip.tokenize([query_text]).to(device)
    
#     with torch.no_grad():
#         text_embedding = model_text(text_tokens)
    
#     return text_embedding.cpu()


# def compute_similarity_matrix(embeddings):
#     """Compute cosine similarity matrix for embeddings"""
#     embeddings_norm = F.normalize(embeddings, dim=1)
#     similarity_matrix = torch.mm(embeddings_norm, embeddings_norm.T)
#     return similarity_matrix.numpy()


# def compute_query_relevance(segment_embeddings, query_embedding):
#     """Compute relevance scores between segments and query"""
#     segment_embeddings_norm = F.normalize(segment_embeddings, dim=1)
#     query_embedding_norm = F.normalize(query_embedding, dim=1)
    
#     relevance_scores = torch.mm(segment_embeddings_norm, query_embedding_norm.T).squeeze()
#     if relevance_scores.dim() == 0:  # Single segment case
#         relevance_scores = relevance_scores.unsqueeze(0)
#     return relevance_scores.numpy()


# def select_best_segment_submodular(segment_embeddings, query_embedding, method='graph_cut'):
#     """
#     Use submodular optimization to select the best segment from a video
    
#     Args:
#         segment_embeddings: Tensor of shape (num_segments, embedding_dim)
#         query_embedding: Tensor of shape (1, embedding_dim)
#         method: Submodular function to use
    
#     Returns:
#         best_segment_idx: Index of the best segment
#         relevance_score: Relevance score of the best segment
#     """
#     num_segments = segment_embeddings.shape[0]
    
#     if num_segments == 1:
#         # Only one segment, return it
#         relevance = compute_query_relevance(segment_embeddings, query_embedding)
#         return 0, float(relevance[0])
    
#     # Compute similarity matrix between segments
#     similarity_matrix = compute_similarity_matrix(segment_embeddings)
    
#     # Compute query relevance for each segment
#     query_relevance = compute_query_relevance(segment_embeddings, query_embedding)
    
#     if method == 'facility_location':
#         obj_func = FacilityLocationFunction(
#             n=num_segments,
#             sijs=similarity_matrix,
#             separate_rep=False,
#             mode='dense'
#         )
        
#     elif method == 'graph_cut':
#         # Graph Cut: Best for query-focused selection
#         obj_func = GraphCutFunction(
#             n=num_segments,
#             mode='dense',
#             sijs=similarity_matrix,
#             query=query_relevance,
#             queryMode='dense',
#             lambdaVal=0.8  # Higher weight on query relevance
#         )
        
#     elif method == 'disparity_min':
#         obj_func = DisparityMinFunction(
#             n=num_segments,
#             sijs=similarity_matrix,
#             mode='dense'
#         )
        
#     elif method == 'log_determinant':
#         obj_func = LogDeterminantFunction(
#             n=num_segments,
#             sijs=similarity_matrix,
#             lambdaVal=1.0,
#             query=query_relevance,
#             queryMode='dense',
#             mode='dense'
#         )
        
#     else:
#         raise ValueError(f"Unknown method: {method}")
    
#     # Select best segment (budget=1 to get single best segment)
#     greedyList = obj_func.maximize(
#         budget=1,
#         optimizer='LazyGreedy',
#         stopIfZeroGain=False,
#         stopIfNegativeGain=False,
#         verbose=False
#     )
    
#     best_segment_idx = greedyList[0][0]
#     relevance_score = query_relevance[best_segment_idx]
    
#     return best_segment_idx, float(relevance_score)


# def save_segment_frames(segment_images, output_dir, video_name, segment_idx, 
#                         segment_info, relevance_score):
#     """Save frames from a segment"""
#     os.makedirs(output_dir, exist_ok=True)
    
#     video_name_clean = os.path.splitext(video_name)[0]
    
#     # segment_images shape: (num_frames, C, H, W)
#     num_frames = segment_images.shape[0]
    
#     print(f"Saving {num_frames} frames from segment {segment_idx}...")
    
#     for frame_idx in range(num_frames):
#         frame = segment_images[frame_idx]  # (C, H, W)
        
#         # Convert to numpy and transpose to (H, W, C)
#         frame_np = frame.cpu().numpy().transpose(1, 2, 0)
        
#         # Denormalize (ImageNet normalization)
#         mean = np.array([0.485, 0.456, 0.406])
#         std = np.array([0.229, 0.224, 0.225])
#         frame_np = frame_np * std + mean
#         frame_np = np.clip(frame_np * 255, 0, 255).astype(np.uint8)
        
#         # Save as image
#         img = Image.fromarray(frame_np)
#         original_frame_idx = segment_info['frame_indices'][frame_idx]
#         output_path = os.path.join(
#             output_dir, 
#             f'{video_name_clean}_seg{segment_idx:02d}_frame{frame_idx:02d}_orig{original_frame_idx:04d}.jpg'
#         )
#         img.save(output_path)
    
#     print(f"Frames saved to: {output_dir}")
    
#     # Save segment metadata
#     metadata_path = os.path.join(output_dir, f'{video_name_clean}_segment_metadata.txt')
#     with open(metadata_path, 'w') as f:
#         f.write("="*60 + "\n")
#         f.write("SELECTED SEGMENT INFORMATION\n")
#         f.write("="*60 + "\n\n")
#         f.write(f"Video Name: {video_name}\n")
#         f.write(f"Selected Segment Index: {segment_idx}\n")
#         f.write(f"Relevance Score: {relevance_score:.4f}\n")
#         f.write(f"Start Frame: {segment_info['start_frame']}\n")
#         f.write(f"End Frame: {segment_info['end_frame']}\n")
#         f.write(f"Number of Frames: {num_frames}\n")
#         f.write(f"Frame Indices: {segment_info['frame_indices']}\n")
    
#     print(f"Metadata saved to: {metadata_path}")


# def main():
#     parser = argparse.ArgumentParser(description='Query-based Video Segment Retrieval with Submodular Selection')
#     parser.add_argument('--config', '-cfg', default='configs/ucfcrime.yaml')
#     parser.add_argument('--query', type=str, required=True, help='Query text to search for')
#     parser.add_argument('--batch_size', type=int, default=1, 
#                        help='Batch size (keep as 1 for per-video processing)')
#     parser.add_argument('--output_dir', default='./retrieved_segments', 
#                        help='Directory to save the matching segments')
#     parser.add_argument('--overlap', type=float, default=0.5,
#                        help='Overlap ratio between segments (0-1)')
#     parser.add_argument('--submodular_method', type=str, default='graph_cut',
#                        choices=['facility_location', 'graph_cut', 'disparity_min', 'log_determinant'],
#                        help='Submodular function to use for segment selection')
#     parser.add_argument('--num_videos', type=int, default=None,
#                        help='Number of videos to process (None for all)')
    
#     args = parser.parse_args()
    
#     # Load config
#     with open(args.config, 'r') as f:
#         config = yaml.load(f, Loader=yaml.FullLoader)
#     config = DotMap(config)
    
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     print("="*80)
#     print("CONFIGURATION")
#     print("="*80)
#     print(f"Device: {device}")
#     print(f"Config: {args.config}")
#     print(f"Dataset: {config.data.dataset}")
#     print(f"Frames per segment: {config.data.num_segments}")
#     print(f"Segment overlap: {args.overlap}")
#     print(f"Submodular method: {args.submodular_method}")
#     print(f"Query: '{args.query}'")
#     print("="*80)
    
#     # Load CLIP model
#     print(f"\nLoading CLIP model: {config.network.arch}")
#     model, clip_state_dict = clip.load(
#         config.network.arch, 
#         device=device, 
#         jit=False,
#         tsm=config.network.tsm, 
#         T=config.data.num_segments,
#         dropout=config.network.drop_out, 
#         emb_dropout=config.network.emb_dropout,
#         pretrain=config.network.init, 
#         joint=config.network.joint
#     )
    
#     # Initialize visual prompt fusion model
#     fusion_model = visual_prompt(
#         config.network.sim_header, 
#         clip_state_dict, 
#         config.data.num_segments
#     )
    
#     # Wrap models
#     model_text = TextCLIP(model)
#     model_image = ImageCLIP(model)
    
#     model_text = torch.nn.DataParallel(model_text).cuda()
#     model_image = torch.nn.DataParallel(model_image).cuda()
#     fusion_model = torch.nn.DataParallel(fusion_model).cuda()
    
#     # Load checkpoint
#     checkpoint_path = config.pretrain
#     print(f"Loading checkpoint: {checkpoint_path}")
    
#     if not os.path.exists(checkpoint_path):
#         print(f"ERROR: Checkpoint not found at {checkpoint_path}")
#         return
    
#     checkpoint = torch.load(checkpoint_path, map_location=device)
    
#     if 'model_state_dict' in checkpoint:
#         model.load_state_dict(checkpoint['model_state_dict'])
#         print("✓ Loaded model_state_dict")
    
#     if 'fusion_model_state_dict' in checkpoint:
#         fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
#         print("✓ Loaded fusion_model_state_dict")
    
#     if 'epoch' in checkpoint:
#         print(f"✓ Checkpoint epoch: {checkpoint['epoch']}")
    
#     # Convert weights for multi-GPU
#     if device != "cpu":
#         clip.model.convert_weights(model_text)
#         clip.model.convert_weights(model_image)
    
#     # Prepare dataset
#     print("\nPreparing dataset...")
#     transform = get_augmentation(False, config)
    
#     dataset = SegmentedVideoDataset(
#         list_file=config.data.val_list,
#         label_file=config.data.label_list,
#         num_segments=config.data.num_segments,
#         overlap=args.overlap,
#         image_tmpl=config.data.image_tmpl,
#         transform=transform,
#         index_bias=getattr(config.data, 'index_bias', 1)
#     )
    
#     data_loader = DataLoader(
#         dataset, 
#         batch_size=1,  # Process one video at a time
#         num_workers=config.data.workers, 
#         shuffle=False,
#         collate_fn=collate_fn,
#         pin_memory=True
#     )
    
#     print(f"Dataset loaded: {len(dataset)} videos")
#     print(f"Class names: {dataset.class_names}")
    
#     # Extract query embedding once
#     query_embedding = extract_query_embedding(model_text, args.query, device)
    
#     # Process each video
#     print("\n" + "="*80)
#     print("PROCESSING VIDEOS")
#     print("="*80)
    
#     results = []
#     num_videos_to_process = args.num_videos if args.num_videos else len(dataset)
    
#     for video_idx, batch in enumerate(tqdm(data_loader, total=num_videos_to_process)):
#         if video_idx >= num_videos_to_process:
#             break
        
#         video_data = batch[0]  # Since batch_size=1
        
#         segments = video_data['segments']  # (num_segments_in_video, num_frames, C, H, W)
#         video_name = video_data['video_name']
#         label = video_data['label']
#         num_segments = video_data['num_segments']
#         segment_info_list = video_data['segment_info']
        
#         print(f"\n[Video {video_idx+1}/{num_videos_to_process}] {video_name}")
#         print(f"  Number of segments: {num_segments}")
#         print(f"  Label: {dataset.class_names[label]}")
        
#         # Extract embeddings for all segments
#         segment_embeddings = extract_segment_embeddings(
#             model_image, fusion_model, segments, device, config
#         )
        
#         # Use submodular optimization to find best segment
#         best_segment_idx, relevance_score = select_best_segment_submodular(
#             segment_embeddings, query_embedding, method=args.submodular_method
#         )
        
#         best_segment_info = segment_info_list[best_segment_idx]
        
#         print(f"  Best segment: {best_segment_idx}")
#         print(f"  Relevance score: {relevance_score:.4f}")
#         print(f"  Frame range: {best_segment_info['start_frame']}-{best_segment_info['end_frame']}")
        
#         # Save results
#         video_output_dir = os.path.join(args.output_dir, f"video_{video_idx:04d}_{os.path.splitext(video_name)[0]}")
        
#         # Save the best segment frames
#         best_segment_images = segments[best_segment_idx]
#         save_segment_frames(
#             best_segment_images, 
#             video_output_dir, 
#             video_name,
#             best_segment_idx, 
#             best_segment_info, 
#             relevance_score
#         )
        
#         results.append({
#             'video_idx': video_idx,
#             'video_name': video_name,
#             'label': dataset.class_names[label],
#             'num_segments': num_segments,
#             'best_segment_idx': best_segment_idx,
#             'relevance_score': relevance_score,
#             'segment_info': best_segment_info
#         })
    
#     # Save overall results
#     print("\n" + "="*80)
#     print("SAVING OVERALL RESULTS")
#     print("="*80)
    
#     overall_results_path = os.path.join(args.output_dir, 'overall_results.txt')
#     with open(overall_results_path, 'w') as f:
#         f.write("="*80 + "\n")
#         f.write("QUERY-BASED VIDEO SEGMENT RETRIEVAL RESULTS\n")
#         f.write("="*80 + "\n\n")
#         f.write(f"Query: {args.query}\n")
#         f.write(f"Submodular Method: {args.submodular_method}\n")
#         f.write(f"Frames per Segment: {config.data.num_segments}\n")
#         f.write(f"Segment Overlap: {args.overlap}\n")
#         f.write(f"Total Videos Processed: {len(results)}\n\n")
#         f.write("="*80 + "\n")
#         f.write("PER-VIDEO RESULTS\n")
#         f.write("="*80 + "\n\n")
        
#         for result in results:
#             f.write(f"Video {result['video_idx']+1}: {result['video_name']}\n")
#             f.write(f"  Label: {result['label']}\n")
#             f.write(f"  Total Segments: {result['num_segments']}\n")
#             f.write(f"  Best Segment: {result['best_segment_idx']}\n")
#             f.write(f"  Relevance Score: {result['relevance_score']:.4f}\n")
#             f.write(f"  Frame Range: {result['segment_info']['start_frame']}-{result['segment_info']['end_frame']}\n")
#             f.write("\n")
    
#     print(f"Overall results saved to: {overall_results_path}")
#     print("="*80)
#     print("\nDone!")
    
#     return results


# if __name__ == '__main__':
#     main()













import os
import torch
import torch.nn as nn
from datasets import Action_DATASETS
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import yaml
from dotmap import DotMap
import clip
from modules.Visual_Prompt import visual_prompt
from utils.Text_Prompt import text_prompt
from utils.Augmentation import get_augmentation
import torch.nn.functional as F
from PIL import Image
import numpy as np
import submodlib


# ------------------ CLIP Wrappers ------------------
class TextCLIP(nn.Module):
    def __init__(self, model):
        super(TextCLIP, self).__init__()
        self.model = model

    def forward(self, text):
        return self.model.encode_text(text)


class ImageCLIP(nn.Module):
    def __init__(self, model):
        super(ImageCLIP, self).__init__()
        self.model = model

    def forward(self, image):
        return self.model.encode_image(image)


# ------------------ Video Embeddings ------------------
def extract_video_embeddings(model_image, fusion_model, data_loader, device, config):
    """Extract video embeddings"""
    model_image.eval()
    fusion_model.eval()
    
    video_embeddings = []
    video_indices = []

    print("Extracting video embeddings...")
    with torch.no_grad():
        for images, list_id in data_loader:
            batch_size = images.size(0)

            # images.shape from dataset: (B, H, W, C*T) or (B, H, W, C)
            # Convert to 5D: (B, T, C, H, W)
            if images.ndim == 4:
                # Flatten channel dimension
                # images: (B, H, W, C*T) -> split C*T into (T, C)
                total_channels = images.shape[3]
                C = 3  # RGB
                T = total_channels // C
                H, W = images.shape[1], images.shape[2]

                images = images.view(batch_size, H, W, T, C)  # B,H,W,T,C
                images = images.permute(0, 3, 4, 1, 2)  # B,T,C,H,W

            b, t, c, h, w = images.shape
            images = images.view(b*t, c, h, w).to(device)

            # Pass through CLIP image encoder
            frame_embeddings = model_image(images)
            frame_embeddings = frame_embeddings.view(b, t, -1)
            video_emb = fusion_model(frame_embeddings)

            video_embeddings.append(video_emb.cpu())
            video_indices.extend(list_id)

    video_embeddings = torch.cat(video_embeddings, dim=0)
    print(f"Extracted {len(video_embeddings)} video embeddings")

    return video_embeddings, video_indices



# ------------------ Query Embedding ------------------
def extract_query_embedding(model_text, query_text, device):
    model_text.eval()
    print(f"Processing query: '{query_text}'")
    text_tokens = clip.tokenize([query_text]).to(device)
    with torch.no_grad():
        text_embedding = model_text(text_tokens)
    return text_embedding.cpu()


# ------------------ Submodular Retrieval ------------------
def retrieve_best_video_submod(video_embeddings, query_embedding):
    # Cosine similarity as similarity kernel
    sim_matrix = torch.mm(query_embedding, video_embeddings.T).squeeze(0).numpy()
    # Using Facility Location function from submodlib
    obj = submodlib.FacilityLocationFunction(n=video_embeddings.shape[0],
                                             mode='dense',
                                             sijs=sim_matrix.reshape(1, -1),
                                             separate_rep=False)
    # Select top 1 video
    selected = obj.maximize(budget=1, optimizer='NaiveGreedy')[0]
    best_idx = selected[0]
    best_score = sim_matrix[best_idx]
    return best_idx, best_score


# ------------------ Main ------------------
def main():
    parser = argparse.ArgumentParser(description='Find Most Matching Video Clip')
    parser.add_argument('--config', '-cfg', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--query', type=str, required=True)
    parser.add_argument('--use_train_data', action='store_true')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--output_dir', default='./retrieved_clip')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    config = DotMap(config)
    if args.batch_size:
        config.data.batch_size = args.batch_size

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load CLIP model
    print(f"Loading CLIP model: {config.network.arch}")
    model, clip_state_dict = clip.load(
        config.network.arch, device=device, jit=False,
        tsm=config.network.tsm, T=config.data.num_segments,
        dropout=config.network.drop_out, 
        emb_dropout=config.network.emb_dropout,
        pretrain=config.network.init, 
        joint=config.network.joint
    )

    # Initialize models
    fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, config.data.num_segments)
    model_text = TextCLIP(model)
    model_image = ImageCLIP(model)

    model_text = torch.nn.DataParallel(model_text).cuda()
    model_image = torch.nn.DataParallel(model_image).cuda()
    fusion_model = torch.nn.DataParallel(fusion_model).cuda()

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint)
    model.load_state_dict(checkpoint['model_state_dict'])
    fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
    
    if device != "cpu":
        clip.model.convert_weights(model_text)
        clip.model.convert_weights(model_image)

    # Prepare dataset
    print("Preparing dataset...")
    transform = get_augmentation(False, config)
    data_list = config.data.train_list if args.use_train_data else config.data.val_list

    dataset = Action_DATASETS(
        data_list, config.data.label_list,
        random_shift=False,
        num_segments=config.data.num_segments,
        image_tmpl=config.data.image_tmpl,
        transform=transform
    )

    data_loader = DataLoader(
        dataset,
        batch_size=config.data.batch_size,
        num_workers=config.data.workers,
        shuffle=False,
        pin_memory=True,
        drop_last=False
    )

    classes, num_text_aug, text_dict = text_prompt(dataset)
    print(f"Loaded dataset: {len(dataset)} videos, {len(classes)} classes")

    # Extract video embeddings
    video_embeddings, video_indices = extract_video_embeddings(model_image, fusion_model, data_loader, device, config)

    # Extract query embedding
    query_embedding = extract_query_embedding(model_text, args.query, device)

    # Retrieve best video using submodlib
    best_idx, similarity = retrieve_best_video_submod(video_embeddings, query_embedding)
    best_idx_in_dataset = video_indices[best_idx]

    # Get actual video and class
    images, label = dataset[best_idx_in_dataset]
    class_name = classes[label]
    video_record = dataset.video_list[best_idx_in_dataset]
    video_path = video_record.path
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    print("\n" + "="*80)
    print("RESULT")
    print("="*80)
    print(f"Query: '{args.query}'")
    print(f"Best matching video: {video_name}")
    print(f"Video index: {best_idx_in_dataset}")
    print(f"Similarity score: {similarity:.4f}")
    print(f"Video class: {class_name}")
    print("="*80)

    # Save frames
    os.makedirs(args.output_dir, exist_ok=True)
    if isinstance(images, torch.Tensor):
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.dim() == 4:
            num_frames = images.shape[0]
            for frame_idx in range(num_frames):
                frame = images[frame_idx]
                frame_np = frame.numpy().transpose(1, 2, 0)
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                frame_np = np.clip(frame_np * std + mean, 0, 1) * 255
                frame_np = frame_np.astype(np.uint8)
                img = Image.fromarray(frame_np)
                img.save(os.path.join(args.output_dir, f"{video_name}_frame_{frame_idx:03d}.jpg"))

    # Save metadata
    metadata_path = os.path.join(args.output_dir, f"{video_name}_metadata.txt")
    with open(metadata_path, 'w') as f:
        f.write(f"Query: {args.query}\n")
        f.write(f"Video Name: {video_name}\n")
        f.write(f"Video Index: {best_idx_in_dataset}\n")
        f.write(f"Similarity Score: {similarity:.4f}\n")
        f.write(f"Class: {class_name}\n")

    print(f"Frames and metadata saved to: {args.output_dir}")
    return images, label, best_idx_in_dataset, similarity, video_name


if __name__ == '__main__':
    main()
