# import os
# import clip
# import torch.nn as nn
# import torch
# import cv2
# from pathlib import Path
# import wandb
# import argparse
# import shutil
# import yaml
# from dotmap import DotMap
# import numpy as np
# from modules.Visual_Prompt import visual_prompt
# from utils.Augmentation import get_augmentation
# from utils.Text_Prompt import *  # Assuming this contains a function to get text prompts


# # Define the class that holds the 'classes' attribute
# class SomeDataStructure:
#     def __init__(self, classes):
#         self.classes = classes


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
    

# def infer_on_video(video_path, model, fusion_model, config, device, text_features, classes):
#     # Open the video file
#     cap = cv2.VideoCapture(video_path)
#     frames = []
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#         frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert to RGB
#         # Resize frames to the expected size for CLIP (224x224)
#         frame = cv2.resize(frame, (224, 224))  # Resize frame
#         frames.append(frame)
#     cap.release()

#     # Convert frames to a numpy array and then to a tensor
#     frames = np.array(frames)  # Shape (num_frames, height, width, channels)
#     frames_tensor = torch.tensor(frames).permute(0, 3, 1, 2).float().unsqueeze(0).to(device)  # Shape (1, T, C, H, W)

#     # Extract image features from the frames (assuming model.encode_image can handle this)
#     # Convert the shape to (batch_size * num_frames, C, H, W)
#     frames_tensor = frames_tensor.view(-1, 3, 224, 224)  # Flatten frames to (batch_size * num_frames, C, H, W)

#     # Get image features using the CLIP model (encode_image)
#     image_features = model.encode_image(frames_tensor)  # Shape (batch_size * num_frames, features_dim)

#     # Reshaping image_features to have 3 dimensions [batch_size, num_frames, features_dim]
#     batch_size = 1  # Assuming you process one video at a time
#     num_frames = frames_tensor.size(1)  # Number of frames in the video (this comes from frames_tensor)
#     image_features = image_features.view(batch_size, num_frames, -1)  # (batch_size, num_frames, features_dim)

#     # If necessary, use the fusion model (assuming you want to aggregate features across frames)
#     image_features = fusion_model(image_features)

#     # Normalize the image features
#     image_features /= image_features.norm(dim=-1, keepdim=True)

#     # Normalize text features (assuming they are pre-computed)
#     text_features /= text_features.norm(dim=-1, keepdim=True)

#     # Compute similarity between image and text features
#     similarity = 100.0 * image_features @ text_features.T  # Shape (num_frames, num_classes)
#     similarity = similarity.softmax(dim=-1)  # Apply softmax for probabilities

#     # Get top 1 and top 5 predictions
#     values_1, indices_1 = similarity.topk(1, dim=-1)  # Top-1 class
#     values_5, indices_5 = similarity.topk(5, dim=-1)  # Top-5 classes

#     print(f"Top-1 predicted class: {indices_1}")
#     print(f"Top-5 predicted classes: {indices_5}")

#     return indices_1, indices_5


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--config', '-cfg', default='')
#     parser.add_argument('--video_path', '-v', required=True, help="Path to the video for inference")
#     parser.add_argument('--log_time', default='')

#     args = parser.parse_args()

#     # Load the config file
#     with open(args.config, 'r') as f:
#         config = yaml.load(f, Loader=yaml.FullLoader)

#     # Convert config to DotMap for easier attribute access
#     config = DotMap(config)

#     # Define the working directory
#     working_dir = os.path.join('./exp', config.network.type, config.network.arch, config.data.dataset, args.log_time)
#     wandb.init(mode="disabled")

#     print('-' * 80)
#     print(' ' * 20, "working dir: {}".format(working_dir))
#     print('-' * 80)

#     # Load CLIP model (set jit=False for inference)
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     model, clip_state_dict = clip.load(config.network.arch, device=device, jit=False, tsm=config.network.tsm,
#                                        T=config.data.num_segments, dropout=config.network.drop_out,
#                                        emb_dropout=config.network.emb_dropout)

#     fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, config.data.num_segments)

#     model_text = TextCLIP(model)
#     model_image = ImageCLIP(model)

#     # Move models to the correct device
#     model_text = torch.nn.DataParallel(model_text).to(device)
#     model_image = torch.nn.DataParallel(model_image).to(device)
#     fusion_model = torch.nn.DataParallel(fusion_model).to(device)

#     # Load pretrained model weights if available
#     if config.pretrain:
#         if os.path.isfile(config.pretrain):
#             print(f"Loading checkpoint from {config.pretrain}")
#             checkpoint = torch.load(config.pretrain, map_location=device)
#             model.load_state_dict(checkpoint['model_state_dict'])
#             fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
#         else:
#             print(f"No checkpoint found at {config.pretrain}")

#     # Create data object and pass it to text_prompt
#     data = SomeDataStructure(classes=['Fighting', 'Dancing', 'Talking'])  # Ensure 'classes' exists
#     classes, num_text_aug, text_dict = text_prompt(data)

#     # Generate text features for all classes
#     text_inputs = [clip.tokenize(f"A photo of a {class_name}") for class_name in data.classes]
#     text_inputs = torch.cat(text_inputs, dim=0).to(device)  # Concatenate all text inputs along batch dimension

#     # Generate text features for the classes
#     text_features = model.encode_text(text_inputs)  # Generate text features for the classes

#     # Perform inference on the provided video
#     indices_1, indices_5 = infer_on_video(args.video_path, model, fusion_model, config, device, text_features, classes)

#     # Log or output results
#     print(f"Top-1 class: {indices_1}")
#     print(f"Top-5 classes: {indices_5}")


# if __name__ == '__main__':
#     main()





import os
import clip
import torch.nn as nn
from torch.utils.data import DataLoader
import torch
import cv2
import numpy as np
from PIL import Image
from modules.Visual_Prompt import visual_prompt
from utils.Augmentation import get_augmentation
from utils.Text_Prompt import *
import yaml
from dotmap import DotMap
import argparse
import pprint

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

def load_video(video_path, num_segments, input_size):
    """
    Loads and preprocesses the video.
    :param video_path: Path to the video file.
    :param num_segments: Number of segments the video should be split into.
    :param input_size: The size to resize frames to (height, width).
    :return: Tensor of video frames.
    """
    video = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = total_frames // num_segments

    for i in range(num_segments):
        frame_id = i * frame_interval
        video.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = video.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = Image.fromarray(frame)
            frame = frame.resize((input_size, input_size))  # Resize to the model's input size
            frames.append(np.array(frame))
    
    frames = np.stack(frames, axis=0)
    video.release()
    
    # Convert frames to tensor and normalize
    frames = torch.tensor(frames).float() / 255.0
    frames = frames.permute(0, 3, 1, 2)  # Change shape to (num_segments, channels, height, width)
    
    return frames

def get_class_labels(classes, model, device):
    """
    Generates class labels for action recognition using text prompts.
    :param classes: List of action classes.
    :param model: CLIP model.
    :param device: Device ('cuda' or 'cpu').
    :return: Encoded text features for the classes.
    """
    text_prompts = [f"a photo of action {c}" for c in classes]
    text_inputs = torch.cat([clip.tokenize(txt) for txt in text_prompts]).to(device)
    text_features = model.encode_text(text_inputs)
    text_features /= text_features.norm(dim=-1, keepdim=True)  # Normalize text features
    
    return text_features

def predict_action(video_path, model, fusion_model, classes, device, num_text_aug, input_size=224):
    """
    Predict the action label for the input video.
    :param video_path: Path to the video.
    :param model: The CLIP model.
    :param fusion_model: The fusion model.
    :param classes: List of classes for the action.
    :param device: Device ('cuda' or 'cpu').
    :param num_text_aug: Number of text augmentations.
    :param input_size: Input image size.
    :return: Predicted action label.
    """
    # Load and preprocess the video
    frames = load_video(video_path, num_segments=8, input_size=input_size)  # num_segments from the config
    frames = frames.to(device)
    
    # Get the features of the video using the image model
    image_features = model.encode_image(frames).view(1, -1)  # Flatten the features
    
    # Normalize features
    image_features /= image_features.norm(dim=-1, keepdim=True)
    
    # Get text features for all classes
    text_features = get_class_labels(classes, model, device)
    
    # Calculate similarity between image and text features
    similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
    
    # Get top-1 predicted label
    values, indices = similarity.topk(1, dim=-1)
    predicted_label = classes[indices.item()]
    
    return predicted_label

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-cfg', default='', help="Path to the config file")
    parser.add_argument('--video_path', '-vp', required=True, help="Path to the unknown video for prediction")
    args = parser.parse_args()

    # Load configuration
    with open(args.config, 'r') as f:
        config = DotMap(yaml.load(f, Loader=yaml.FullLoader))  # Use DotMap to access attributes like 'config.network.arch'

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load CLIP model
    model, clip_state_dict = clip.load(config.network.arch, device=device, jit=False)

    # Load Fusion Model (for combining features)
    fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, config.data.num_segments)
    model_text = TextCLIP(model)
    model_image = ImageCLIP(model)

    model_text = torch.nn.DataParallel(model_text).to(device)
    model_image = torch.nn.DataParallel(model_image).to(device)
    fusion_model = torch.nn.DataParallel(fusion_model).to(device)

    # Load classes for the model
    classes = ["action1", "action2", "action3"]  # Replace with actual class labels from your dataset
    num_text_aug = len(classes)  # Based on how many text augments you generate

    # Load the pre-trained model checkpoint if available
    if config.pretrain:
        checkpoint = torch.load(config.pretrain)
        model.load_state_dict(checkpoint['model_state_dict'])
        fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
        print("Model checkpoint loaded.")

    # Predict the action for the unknown video
    predicted_label = predict_action(args.video_path, model, fusion_model, classes, device, num_text_aug)
    
    print(f"Predicted Action Label: {predicted_label}")

if __name__ == '__main__':
    main()
