# Code for "ActionCLIP: ActionCLIP: A New Paradigm for Action Recognition"
# arXiv:
# Mengmeng Wang, Jiazheng Xing, Yong Liu

import torch.utils.data as data
import os
import os.path
import numpy as np
from numpy.random import randint
import pdb
import io
import time
import pandas as pd
import torchvision
import random
from PIL import Image, ImageOps
import cv2
import numbers
import math
import torch
from randaugment import RandAugment


class GroupTransform(object):
    def __init__(self, transform):
        self.worker = transform

    def __call__(self, img_group):
        return [self.worker(img) for img in img_group]
    
class ToTorchFormatTensor(object):
    """ Converts a PIL.Image (RGB) or numpy.ndarray (H x W x C) in the range [0, 255]
    to a torch.FloatTensor of shape (C x H x W) in the range [0.0, 1.0] """
    def __init__(self, div=True):
        self.div = div

    def __call__(self, pic):
        if isinstance(pic, np.ndarray):
            img = torch.from_numpy(pic).permute(2, 0, 1).contiguous()
        else:
            img = torch.ByteTensor(torch.ByteStorage.from_buffer(pic.tobytes()))
            img = img.view(pic.size[1], pic.size[0], len(pic.mode))
            img = img.transpose(0, 1).transpose(0, 2).contiguous()
        return img.float().div(255) if self.div else img.float()

class Stack(object):

    def __init__(self, roll=False):
        self.roll = roll

    def __call__(self, img_group):
        if img_group[0].mode == 'L':
            return np.concatenate([np.expand_dims(x, 2) for x in img_group], axis=2)
        elif img_group[0].mode == 'RGB':
            if self.roll:
                print(len(img_group))
                return np.concatenate([np.array(x)[:, :, ::-1] for x in img_group], axis=2)
            else:
                print(len(img_group))
                rst = np.concatenate(img_group, axis=2)
                return rst

    
class VideoRecord(object):
    def __init__(self, row):
        self._data = row

    @property
    def path(self):
        return self._data[0]

    @property
    def num_frames(self):
        return int(self._data[1])

    @property
    def label(self):
        return int(self._data[2])


class Action_DATASETS(data.Dataset):
    def __init__(self, list_file, labels_file,
                 num_segments=1, new_length=1,
                 image_tmpl='img_{:04d}.jpg', transform=None,
                 random_shift=True, test_mode=False, index_bias=1):

        self.list_file = list_file
        self.num_segments = num_segments
        self.seg_length = new_length
        self.image_tmpl = image_tmpl
        self.transform = transform
        self.random_shift = random_shift
        self.test_mode = test_mode
        self.loop=False
        self.index_bias = index_bias
        self.labels_file = labels_file

        if self.index_bias is None:
            if self.image_tmpl == "frame{:d}.jpg":
                self.index_bias = 0
            else:
                self.index_bias = 1
        self._parse_list()
        self.initialized = False

    def _load_image(self, directory, idx):

        return [Image.open(os.path.join(directory, self.image_tmpl.format(idx))).convert('RGB')]
    @property
    def total_length(self):
        return self.num_segments * self.seg_length
    
    @property
    def classes(self):
        classes_all = pd.read_csv(self.labels_file)
        return classes_all.values.tolist()
    
    def _parse_list(self):
        self.video_list = [VideoRecord(x.strip().split(' ')) for x in open(self.list_file)]

    def _sample_indices(self, record):
        if record.num_frames <= self.total_length:
            if self.loop:
                return np.mod(np.arange(
                    self.total_length) + randint(record.num_frames // 2),
                    record.num_frames) + self.index_bias
            offsets = np.concatenate((
                np.arange(record.num_frames),
                randint(record.num_frames,
                        size=self.total_length - record.num_frames)))
            return np.sort(offsets) + self.index_bias
        offsets = list()
        ticks = [i * record.num_frames // self.num_segments
                 for i in range(self.num_segments + 1)]

        for i in range(self.num_segments):
            tick_len = ticks[i + 1] - ticks[i]
            tick = ticks[i]
            if tick_len >= self.seg_length:
                tick += randint(tick_len - self.seg_length + 1)
            offsets.extend([j for j in range(tick, tick + self.seg_length)])
        return np.array(offsets) + self.index_bias

    def _get_val_indices(self, record):
        if self.num_segments == 1:
            return np.array([record.num_frames //2], dtype=int) + self.index_bias
        
        if record.num_frames <= self.total_length:
            if self.loop:
                return np.mod(np.arange(self.total_length), record.num_frames) + self.index_bias
            return np.array([i * record.num_frames // self.total_length
                             for i in range(self.total_length)], dtype=int) + self.index_bias
        offset = (record.num_frames / self.num_segments - self.seg_length) / 2.0
        return np.array([i * record.num_frames / self.num_segments + offset + j
                         for i in range(self.num_segments)
                         for j in range(self.seg_length)], dtype=int) + self.index_bias

    def __getitem__(self, index):
        record = self.video_list[index]
        segment_indices = self._sample_indices(record) if self.random_shift else self._get_val_indices(record)
        return self.get(record, segment_indices)

    def __call__(self, img_group):
        return [self.worker(img) for img in img_group]


    def get(self, record, indices):
        images = list()
        for i, seg_ind in enumerate(indices):
            p = int(seg_ind)
            try:
                seg_imgs = self._load_image(record.path, p)
            except OSError:
                print('ERROR: Could not read image "{}"'.format(record.path))
                print('invalid indices: {}'.format(indices))
                raise
            images.extend(seg_imgs)
        process_data = self.transform(images)
        return process_data, record.label
        # return process_data

    def __len__(self):
        return len(self.video_list)















# import torch.utils.data as data
# import os
# import numpy as np
# from numpy.random import randint
# import pandas as pd
# from PIL import Image
# import torchvision.transforms as T  # Importing torchvision transforms


# class VideoRecord(object):
#     def __init__(self, row):
#         self._data = row

#     @property
#     def path(self):
#         return self._data[0]

#     @property
#     def num_frames(self):
#         return int(self._data[1])


# class Action_DATASETS(data.Dataset):
#     def __init__(self, list_file, labels_file,
#                  num_segments=1, new_length=1,
#                  image_tmpl='frame_{:04d}.jpg', transform=None,
#                  random_shift=True, test_mode=False, index_bias=1):
        
#         self.list_file = list_file
#         self.num_segments = num_segments
#         self.seg_length = new_length
#         self.image_tmpl = image_tmpl
#         self.transform = transform
#         self.random_shift = random_shift
#         self.test_mode = test_mode
#         self.loop = False
#         self.index_bias = index_bias
#         self.labels_file = labels_file
        
#         if self.index_bias is None:
#             if self.image_tmpl == "frame_{:04d}.jpg":
#                 self.index_bias = 0
#             else:
#                 self.index_bias = 1
#         self._parse_list()
#         self.initialized = False

#     @property
#     def classes(self):
#         # Ensure the labels file exists
#         if not os.path.exists(self.labels_file):
#             raise FileNotFoundError(f"Labels file {self.labels_file} not found.")
        
#         classes_all = pd.read_csv(self.labels_file)
#         return classes_all.values.tolist()

#     def _load_image(self, directory, filename):
#         # Convert 'filename' to a string formatted like 'frame_0001.jpg' or 'frame_0002.jpg'
#         if isinstance(filename, int):  # If filename is an integer
#             filename = self.image_tmpl.format(filename)  # Format it with image_tmpl
        
#         img_path = os.path.join(directory, filename)
        
#         if os.path.exists(img_path):
#             return [Image.open(img_path).convert('RGB')]
#         else:
#             # Handle the missing image case, return a placeholder image instead
#             print(f"Missing image: {img_path}")
#             # Create a blank placeholder image (e.g., 224x224, RGB)
#             placeholder_image = Image.new('RGB', (224, 224), (128, 128, 128))  # Gray image as a placeholder
#             return [placeholder_image]  # Return the placeholder image


#     @property
#     def total_length(self):
#         return self.num_segments * self.seg_length
    
#     def _parse_list(self):
#         self.video_list = [VideoRecord(x.strip().split(' ')) for x in open(self.list_file)]

#     def _sample_indices(self, record):
#         if record.num_frames <= self.total_length:
#             if self.loop:
#                 return np.mod(np.arange(self.total_length) + randint(record.num_frames // 2),
#                     record.num_frames) + self.index_bias
#             offsets = np.concatenate((
#                 np.arange(record.num_frames),
#                 randint(record.num_frames,
#                         size=self.total_length - record.num_frames)))
#             return np.sort(offsets) + self.index_bias
#         offsets = list()
#         ticks = [i * record.num_frames // self.num_segments
#                  for i in range(self.num_segments + 1)]

#         for i in range(self.num_segments):
#             tick_len = ticks[i + 1] - ticks[i]
#             tick = ticks[i]
#             if tick_len >= self.seg_length:
#                 tick += randint(tick_len - self.seg_length + 1)
#             offsets.extend([j for j in range(tick, tick + self.seg_length)])
#         return np.array(offsets) + self.index_bias

#     def _get_val_indices(self, record):
#         if self.num_segments == 1:
#             return np.array([record.num_frames // 2], dtype=int) + self.index_bias
        
#         if record.num_frames <= self.total_length:
#             if self.loop:
#                 return np.mod(np.arange(self.total_length), record.num_frames) + self.index_bias
#             return np.array([i * record.num_frames // self.total_length
#                              for i in range(self.total_length)], dtype=int) + self.index_bias
#         offset = (record.num_frames / self.num_segments - self.seg_length) / 2.0
#         return np.array([i * record.num_frames / self.num_segments + offset + j
#                          for i in range(self.num_segments)
#                          for j in range(self.seg_length)], dtype=int) + self.index_bias

#     def __getitem__(self, index):
#         record = self.video_list[index]
#         segment_indices = self._sample_indices(record) if self.random_shift else self._get_val_indices(record)
#         return self.get(record, segment_indices)

#     def get(self, record, indices):
#         images = list()
#         for i, seg_ind in enumerate(indices):
#             p = int(seg_ind)
#             seg_imgs = self._load_image(record.path, p)
#             if seg_imgs:  # Only add to images if seg_imgs is not empty
#                 images.extend(seg_imgs)

#         if not images:
#             print(f"Warning: No valid frames found for video: {record.path}")
        
#         # Define a transformation pipeline
#         transform = T.Compose([
#             T.Resize((224, 224)),  # Resize images to (224, 224) for consistency
#             T.ToTensor(),          # Convert PIL image to tensor with shape [C, H, W]
#         ])
        
#         # Apply transformation to each image
#         transformed_images = [transform(img) for img in images]
        
#         # If you have a custom transformation (e.g., augmentations), apply them as well
#         process_data = self.transform(transformed_images) if transformed_images else None
        
#         return process_data

#     def __len__(self):
#         return len(self.video_list)
 



















# import torch.utils.data as data
# import os
# import numpy as np
# import pandas as pd
# import torchvision
# import torch
# from PIL import Image
# import submodlib.functions as modfunc  
# import torchvision.models as models

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

# class Action_DATASETS(data.Dataset):
#     def __init__(self, list_file, labels_file, num_segments=8, new_length=2,
#                  image_tmpl='frame_{:04d}.jpg', transform=None, random_shift=True, test_mode=False, index_bias=1):
#         self.list_file = list_file
#         self.labels_file = labels_file
#         self.num_segments = num_segments
#         self.seg_length = new_length
#         self.image_tmpl = image_tmpl
#         self.transform = transform
#         self.random_shift = random_shift
#         self.test_mode = test_mode
#         self.index_bias = index_bias
#         self._parse_list()

#         self.feature_extractor = models.resnet50(pretrained=True).to(device)
#         self.feature_extractor = torch.nn.Sequential(*list(self.feature_extractor.children())[:-1])
#         self.feature_extractor.eval()

#         self.image_transform = torchvision.transforms.Compose([
#             torchvision.transforms.Resize((224, 224)),
#             torchvision.transforms.ToTensor(),
#             torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#         ])

#     def _load_image(self, directory, idx):
#         corrected_idx = max(1, idx)
#         img_path = os.path.join(directory, self.image_tmpl.format(corrected_idx))
        
#         if not os.path.exists(img_path):
#             img_path = os.path.join(directory, self.image_tmpl.format(1))
        
#         if os.path.exists(img_path):
#             return [Image.open(img_path).convert('RGB')]
#         else:
#             raise FileNotFoundError(f"Image {img_path} not found.")

#     @property
#     def total_length(self):
#         return self.num_segments * self.seg_length
    
#     @property
#     def classes(self):
#         classes_all = pd.read_csv(self.labels_file)
#         return classes_all.values.tolist()

#     def _parse_list(self):
#         self.video_list = [VideoRecord(x.strip().split(' ')) for x in open(self.list_file)]

#     def extract_features(self, image_list):
#         image_tensors = torch.stack([self.image_transform(img) for img in image_list])
#         with torch.no_grad():
#             image_tensors = image_tensors.to(next(self.feature_extractor.parameters()).device)  # Ensure same device
#             features = self.feature_extractor(image_tensors).squeeze(-1).squeeze(-1)
#         return features.cpu().numpy()

#     def _sample_indices(self, record):
#         total_frames = record.num_frames
#         if total_frames <= self.total_length:
#             return np.arange(total_frames) + self.index_bias

#         ticks = np.linspace(0, total_frames - 1, self.num_segments + 1, dtype=int)
#         selected_indices = []

#         for i in range(self.num_segments):
#             segment_frames = list(range(ticks[i], ticks[i + 1]))
#             segment_images = [self._load_image(record.path, idx)[0] for idx in segment_frames]
            
#             featuremat = self.extract_features(segment_images)
#             b_function = modfunc.facilityLocation.FacilityLocationFunction(n=len(segment_frames), mode="dense", data = featuremat, metric="cosine")
#             selected = b_function.maximize(budget=self.seg_length, optimizer="NaiveGreedy")
            
#             selected_frames = [segment_frames[idx[0]] for idx in selected]
#             selected_indices.extend(selected_frames)

#         return np.array(selected_indices)

#     def _get_val_indices(self, record):
#         return np.linspace(0, record.num_frames - 1, self.total_length, dtype=int) + self.index_bias

#     def __getitem__(self, index):
#         record = self.video_list[index]
#         segment_indices = self._sample_indices(record) if self.random_shift else self._get_val_indices(record)
#         images, label = self.get(record, segment_indices)
#         return torch.stack(images), torch.tensor(label, dtype=torch.long)

#     def get(self, record, indices):
#         images = []
#         for seg_ind in indices:
#             p = int(seg_ind)
#             try:
#                 seg_imgs = self._load_image(record.path, p)
#             except OSError:
#                 raise FileNotFoundError(f'Error loading image: {record.path}')
#             images.append(self.image_transform(seg_imgs[0]))
        
#         return images, record.label

#     def __len__(self):
#         return len(self.video_list)
