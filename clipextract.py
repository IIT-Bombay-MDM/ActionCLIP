import os
import torch
import torch.nn as nn
from datasets import Action_DATASETS
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import yaml
from dotmap import DotMap
import numpy as np
from submodlib import GraphCutFunction
from submodlib.helper import create_kernel
import pickle
import clip
from modules.Visual_Prompt import visual_prompt
from utils.Text_Prompt import text_prompt
from utils.Augmentation import get_augmentation
from utils.tools import *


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


def extract_video_embeddings(model_image, fusion_model, data_loader, device, config):
    """
    Extract video embeddings using the same pipeline as training:
    image -> model_image -> fusion_model -> final video embedding
    """
    model_image.eval()
    fusion_model.eval()
    
    video_embeddings = []
    labels_list = []
    
    print("Extracting video embeddings...")
    with torch.no_grad():
        for images, list_id in tqdm(data_loader):
            # Process images exactly as in training
            images = images.view((-1, config.data.num_segments, 3) + images.size()[-2:])
            b, t, c, h, w = images.size()
            images = images.to(device).view(-1, c, h, w)
            
            # Extract image features
            image_embedding = model_image(images)
            image_embedding = image_embedding.view(b, t, -1)
            
            # Apply visual prompt fusion to get final video embedding
            image_embedding = fusion_model(image_embedding)
            
            video_embeddings.append(image_embedding.cpu())
            labels_list.extend(list_id.numpy())
    
    video_embeddings = torch.cat(video_embeddings, dim=0)
    labels_list = np.array(labels_list)
    
    print(f"Extracted {len(video_embeddings)} video embeddings")
    print(f"Video embedding shape: {video_embeddings.shape}")
    
    return video_embeddings, labels_list


def extract_text_query_embedding(model, model_text, query_text, device):
    """
    Extract text embedding for user query
    """
    model_text.eval()
    
    print(f"\nProcessing query: '{query_text}'")
    
    # Tokenize the query text
    text_tokens = clip.tokenize([query_text]).to(device)
    
    with torch.no_grad():
        # Extract text embedding
        text_embedding = model_text(text_tokens)
    
    print(f"Query embedding shape: {text_embedding.shape}")
    
    return text_embedding.cpu()


def query_based_retrieval(video_embeddings, query_embedding, labels, budget, lambda_val=0.8):
    """
    Use submodlib's Graph Cut for query-based video retrieval
    
    Args:
        video_embeddings: torch.Tensor (N, D) - video embeddings
        query_embedding: torch.Tensor (1, D) - query text embedding
        labels: np.array (N,) - video labels
        budget: int - number of videos to retrieve
        lambda_val: float - trade-off between query relevance (high) and diversity (low)
    """
    print("\n" + "="*80)
    print("QUERY-BASED RETRIEVAL USING SUBMODLIB")
    print("="*80)
    
    # Convert to numpy
    video_emb_np = video_embeddings.numpy()
    query_emb_np = query_embedding.numpy().squeeze()
    
    N = len(video_emb_np)
    
    # Compute similarity kernel between videos (for diversity)
    print("Computing video similarity kernel...")
    video_kernel = create_kernel(video_emb_np, metric='cosine', method='sklearn')
    
    # Compute query similarities (for relevance)
    print("Computing query-video similarities...")
    from sklearn.metrics.pairwise import cosine_similarity
    query_sims = cosine_similarity(query_emb_np.reshape(1, -1), video_emb_np).flatten()
    
    print(f"Query similarities - Min: {query_sims.min():.4f}, Max: {query_sims.max():.4f}, Mean: {query_sims.mean():.4f}")
    
    # Use Graph Cut for query-based selection
    print(f"\nRunning Graph Cut with budget={budget}, lambda={lambda_val}")
    print(f"  Lambda={lambda_val}: Higher value favors query relevance, lower favors diversity")
    
    gc_obj = GraphCutFunction(
        n=N, 
        mode="dense",
        lambdaVal=lambda_val,
        separate_rep=False,
        gijs=video_kernel,
        query_sijs=query_sims
    )
    
    subset = gc_obj.maximize(
        budget=budget,
        optimizer='LazyGreedy',
        stopIfZeroGain=False,
        stopIfNegativeGain=False
    )
    
    selected_indices = [x[0] for x in subset]
    gains = [x[1] for x in subset]
    
    return selected_indices, gains, query_sims


def save_results(selected_indices, gains, query_sims, labels, query_text, output_path):
    """Save retrieval results"""
    results = {
        'query_text': query_text,
        'selected_indices': selected_indices,
        'gains': gains,
        'query_similarities': query_sims,
        'selected_labels': labels[selected_indices],
        'selected_query_sims': query_sims[selected_indices]
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(results, f)
    
    print(f"\nResults saved to {output_path}")


def extract_selected_clips(dataset, selected_indices, output_dir, query_text):
    """
    Extract the actual video clips for selected indices
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nExtracting {len(selected_indices)} selected video clips...")
    
    extracted_clips = []
    
    for rank, idx in enumerate(tqdm(selected_indices)):
        # Get the clip from dataset
        images, label = dataset[idx]
        
        clip_data = {
            'images': images,
            'label': label,
            'original_index': idx,
            'rank': rank + 1
        }
        extracted_clips.append(clip_data)
        
        # Save individual clip
        clip_filename = f'rank_{rank+1:03d}_idx_{idx:06d}_label_{label}.pt'
        clip_path = os.path.join(output_dir, clip_filename)
        torch.save(clip_data, clip_path)
    
    # Save metadata
    metadata = {
        'query_text': query_text,
        'selected_indices': selected_indices,
        'num_clips': len(extracted_clips),
        'clip_filenames': [f'rank_{rank+1:03d}_idx_{idx:06d}_label_{extracted_clips[rank]["label"]}.pt' 
                          for rank, idx in enumerate(selected_indices)]
    }
    metadata_path = os.path.join(output_dir, 'metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"\nExtracted {len(extracted_clips)} clips to {output_dir}")
    print(f"Metadata saved to {metadata_path}")
    
    return extracted_clips


def print_retrieval_results(selected_indices, gains, query_sims, labels, classes):
    """Print detailed retrieval results"""
    print("\n" + "="*80)
    print("RETRIEVAL RESULTS")
    print("="*80)
    
    print(f"\nTop {len(selected_indices)} retrieved videos:")
    print("-" * 80)
    print(f"{'Rank':<6} {'Index':<8} {'Label':<8} {'Class':<30} {'Query Sim':<12} {'Gain':<10}")
    print("-" * 80)
    
    for rank, (idx, gain) in enumerate(zip(selected_indices, gains), 1):
        label = labels[idx]
        class_name = classes[label] if label < len(classes) else f"Class_{label}"
        query_sim = query_sims[idx]
        print(f"{rank:<6} {idx:<8} {label:<8} {class_name[:28]:<30} {query_sim:<12.4f} {gain:<10.4f}")
    
    # Summary statistics
    selected_query_sims = query_sims[selected_indices]
    print("\n" + "-" * 80)
    print("Summary Statistics:")
    print(f"  Average Query Similarity: {selected_query_sims.mean():.4f}")
    print(f"  Max Query Similarity: {selected_query_sims.max():.4f}")
    print(f"  Min Query Similarity: {selected_query_sims.min():.4f}")
    
    # Class distribution
    selected_labels = labels[selected_indices]
    unique, counts = np.unique(selected_labels, return_counts=True)
    print(f"\nClass Distribution in Retrieved Videos:")
    for cls, count in zip(unique, counts):
        class_name = classes[cls] if cls < len(classes) else f"Class_{cls}"
        print(f"  {class_name}: {count} videos ({count/len(selected_indices)*100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description='ActionCLIP Query-Based Video Retrieval')
    parser.add_argument('--config', '-cfg', required=True, help='Path to config file')
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('--query', type=str, required=True, 
                       help='Text query for video retrieval (e.g., "a person playing basketball")')
    parser.add_argument('--budget', type=int, default=10,
                       help='Number of videos to retrieve')
    parser.add_argument('--lambda_val', type=float, default=0.8,
                       help='Lambda for Graph Cut (0-1): higher=more query relevance, lower=more diversity')
    parser.add_argument('--extract_clips', action='store_true',
                       help='Extract actual video clips for retrieved results')
    parser.add_argument('--output_dir', default='./retrieved_clips',
                       help='Directory to save retrieved clips')
    parser.add_argument('--use_train_data', action='store_true',
                       help='Use training data instead of validation data')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Override batch size from config')
    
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
    print(f"\nLoading CLIP model: {config.network.arch}")
    model, clip_state_dict = clip.load(
        config.network.arch, device=device, jit=False,
        tsm=config.network.tsm, T=config.data.num_segments,
        dropout=config.network.drop_out, 
        emb_dropout=config.network.emb_dropout,
        pretrain=config.network.init, 
        joint=config.network.joint
    )
    
    # Initialize models
    fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, 
                                config.data.num_segments)
    model_text = TextCLIP(model)
    model_image = ImageCLIP(model)
    
    model_text = torch.nn.DataParallel(model_text).cuda()
    model_image = torch.nn.DataParallel(model_image).cuda()
    fusion_model = torch.nn.DataParallel(fusion_model).cuda()
    
    # Load checkpoint
    if os.path.isfile(args.checkpoint):
        print(f"Loading checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint)
        model.load_state_dict(checkpoint['model_state_dict'])
        fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
        print("Checkpoint loaded successfully")
    else:
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    
    # Convert weights
    if device != "cpu":
        clip.model.convert_weights(model_text)
        clip.model.convert_weights(model_image)
    
    # Prepare dataset
    print("\nPreparing dataset...")
    transform = get_augmentation(False, config)
    
    data_list = config.data.train_list if args.use_train_data else config.data.val_list
    data_type = "training" if args.use_train_data else "validation"
    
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
    print(f"Loaded {data_type} dataset: {len(dataset)} videos, {len(classes)} classes")
    
    # Step 1: Extract video embeddings
    print("\n" + "="*80)
    print("STEP 1: EXTRACTING VIDEO EMBEDDINGS")
    print("="*80)
    video_embeddings, labels = extract_video_embeddings(
        model_image, fusion_model, data_loader, device, config
    )
    
    # Step 2: Extract query text embedding
    print("\n" + "="*80)
    print("STEP 2: EXTRACTING QUERY EMBEDDING")
    print("="*80)
    query_embedding = extract_text_query_embedding(
        model, model_text, args.query, device
    )
    
    # Step 3: Query-based retrieval using submodlib
    print("\n" + "="*80)
    print("STEP 3: QUERY-BASED RETRIEVAL")
    print("="*80)
    selected_indices, gains, query_sims = query_based_retrieval(
        video_embeddings, query_embedding, labels, 
        args.budget, args.lambda_val
    )
    
    # Print results
    print_retrieval_results(selected_indices, gains, query_sims, labels, classes)
    
    # Save results
    output_path = os.path.join(args.output_dir, 'retrieval_results.pkl')
    os.makedirs(args.output_dir, exist_ok=True)
    save_results(selected_indices, gains, query_sims, labels, args.query, output_path)
    
    # Extract clips if requested
    if args.extract_clips:
        print("\n" + "="*80)
        print("STEP 4: EXTRACTING SELECTED CLIPS")
        print("="*80)
        extract_selected_clips(dataset, selected_indices, args.output_dir, args.query)
    
    print("\n" + "="*80)
    print("RETRIEVAL COMPLETE!")
    print("="*80)
    print(f"\nQuery: '{args.query}'")
    print(f"Retrieved: {len(selected_indices)} videos")
    print(f"Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()