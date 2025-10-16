# # Code for "ActionCLIP: ActionCLIP: A New Paradigm for Action Recognition"
# # arXiv:
# # Mengmeng Wang, Jiazheng Xing, Yong Liu

from datasets.transforms_ss import *
from randaugment import RandAugment
# from torchvision.transforms import RandAugment


class GroupTransform(object):
    def __init__(self, transform):
        self.worker = transform

    def __call__(self, img_group):
        return [self.worker(img) for img in img_group]

def get_augmentation(training, config):
    input_mean = [0.48145466, 0.4578275, 0.40821073]
    input_std = [0.26862954, 0.26130258, 0.27577711]
    scale_size = config.data.input_size * 256 // 224
    if training:

        unique = torchvision.transforms.Compose([GroupMultiScaleCrop(config.data.input_size, [1, .875, .75, .66]),
                                                 GroupRandomHorizontalFlip(is_sth='some' in config.data.dataset),
                                                 GroupRandomColorJitter(p=0.8, brightness=0.4, contrast=0.4,
                                                                        saturation=0.2, hue=0.1),
                                                 GroupRandomGrayscale(p=0.2),
                                                 GroupGaussianBlur(p=0.0),
                                                 GroupSolarization(p=0.0)]
                                                )
    else:
        unique = torchvision.transforms.Compose([GroupScale(scale_size),
                                                 GroupCenterCrop(config.data.input_size)])

    common = torchvision.transforms.Compose([Stack(roll=False),
                                             ToTorchFormatTensor(div=True),
                                             GroupNormalize(input_mean,
                                                            input_std)])
    return torchvision.transforms.Compose([unique, common])

def randAugment(transform_train,config):
    print('Using RandAugment!')
    transform_train.transforms.insert(0, GroupTransform(RandAugment(config.data.randaug.N, config.data.randaug.M)))
    # transform_train.transforms.insert(0, GroupTransform(RandAugment(config.data.randaug)))

    return transform_train







# Code for "ActionCLIP: ActionCLIP: A New Paradigm for Action Recognition"
# arXiv:
# Mengmeng Wang, Jiazheng Xing, Yong Liu

# import torch
# import torchvision
# from torchvision.transforms import functional as F
# from torchvision.transforms import ToTensor
# from PIL import Image, ImageOps, ImageFilter
# import random
# from torchvision.transforms import ToTensor as TToTensor
# import torchvision.transforms as transforms

# # Define GroupRandomColorJitter for applying color jitter to a group of images
# class GroupRandomColorJitter(object):
#     def __init__(self, p=0.8, brightness=0.4, contrast=0.4,
#                  saturation=0.2, hue=0.1):
#         self.p = p
#         self.worker = torchvision.transforms.ColorJitter(brightness=brightness, contrast=contrast,
#                                                          saturation=saturation, hue=hue)

#     def __call__(self, img_group):
#         v = random.random()
#         if v < self.p:
#             ret = [self.worker(img) for img in img_group]
#             return ret
#         else:
#             return img_group


# # Define GroupRandomHorizontalFlip for applying horizontal flip to a group of images
# class GroupRandomHorizontalFlip(object):
#     def __init__(self, is_sth=False, p=0.5):
#         self.p = p
#         self.is_sth = is_sth

#     def __call__(self, img_group):
#         v = random.random()
#         if v < self.p:
#             return [F.hflip(img) for img in img_group]
#         return img_group


# # Define GroupRandomGrayscale for applying random grayscale to a group of images
# class GroupRandomGrayscale(object):
#     def __init__(self, p=0.2):
#         self.p = p

#     def __call__(self, img_group):
#         v = random.random()
#         if v < self.p:
#             return [F.rgb_to_grayscale(img, num_output_channels=3) for img in img_group]
#         return img_group


# # Define GroupGaussianBlur for applying Gaussian blur to a group of images
# class GroupGaussianBlur(object):
#     def __init__(self, p=0.0, kernel_size=23):
#         self.p = p
#         self.kernel_size = kernel_size

#     def __call__(self, img_group):
#         v = random.random()
#         if v < self.p:
#             return [img.filter(ImageFilter.GaussianBlur(self.kernel_size)) for img in img_group]
#         return img_group


# # Define GroupSolarization for applying solarization to a group of images
# class GroupSolarization(object):
#     def __init__(self, p=0.0, threshold=128):
#         self.p = p
#         self.threshold = threshold

#     def __call__(self, img_group):
#         v = random.random()
#         if v < self.p:
#             return [ImageOps.solarize(img, self.threshold) for img in img_group]
#         return img_group


# # Define GroupMultiScaleCrop for multi-scale cropping
# class GroupMultiScaleCrop(object):
#     def __init__(self, size, scales=[1, 0.875, 0.75, 0.66]):
#         self.size = size
#         self.scales = scales

#     def __call__(self, img_group):
#         cropped_group = []
#         for img in img_group:
#             scale = random.choice(self.scales)
#             new_width = int(img.size[0] * scale)
#             new_height = int(img.size[1] * scale)
#             img_resized = img.resize((new_width, new_height), Image.BICUBIC)
#             left = random.randint(0, new_width - self.size)
#             upper = random.randint(0, new_height - self.size)
#             img_cropped = img_resized.crop((left, upper, left + self.size, upper + self.size))
#             cropped_group.append(img_cropped)
#         return cropped_group


# # Define GroupScale for resizing images in a group
# class GroupScale(object):
#     def __init__(self, size):
#         self.size = size

#     def __call__(self, img_group):
#         return [F.resize(img, self.size) for img in img_group]


# # Define GroupCenterCrop for center cropping a group of images
# class GroupCenterCrop(object):
#     def __init__(self, size):
#         self.size = size

#     def __call__(self, img_group):
#         return [F.center_crop(img, self.size) for img in img_group]


# # Define GroupTransform for applying transformations to a group of images
# class GroupTransform(object):
#     def __init__(self, transform):
#         self.worker = transform

#     def __call__(self, img_group):
#         return [self.worker(img) for img in img_group]


# # Define the Stack transformation to stack images into a tensor
# class Stack(object):
#     def __init__(self, roll=False):
#         self.roll = roll

#     def __call__(self, img_group):
#         # Convert each image to a tensor
#         img_group = [TToTensor()(img) for img in img_group]
#         # Stack the images along a new dimension (usually batch dimension)
#         return torch.stack(img_group, dim=0)


# # Define GroupNormalize for normalizing images in a group
# class GroupNormalize(object):
#     def __init__(self, mean, std):
#         self.mean = mean
#         self.std = std

#     def __call__(self, img_group):
#         return [F.normalize(img, mean=self.mean, std=self.std) for img in img_group]


# # Define the ToTorchFormatTensor transformation to convert images to tensor
# class ToTorchFormatTensor(object):
#     def __init__(self, div=False):
#         self.div = div

#     def __call__(self, img_group):
#         # Convert image to tensor
#         img_group = [TToTensor()(img) for img in img_group]
#         if self.div:
#             return [img / 255.0 for img in img_group]
#         return img_group


# # Function to get augmentations
# def get_augmentation(training, config):
#     input_mean = [0.48145466, 0.4578275, 0.40821073]
#     input_std = [0.26862954, 0.26130258, 0.27577711]
#     scale_size = config.data.input_size * 256 // 224

#     if training:
#         # Define augmentations for training
#         unique = torchvision.transforms.Compose([GroupMultiScaleCrop(config.data.input_size, [1, .875, .75, .66]),
#                                                  GroupRandomHorizontalFlip(is_sth='some' in config.data.dataset),
#                                                  GroupRandomColorJitter(p=0.8, brightness=0.4, contrast=0.4,
#                                                                         saturation=0.2, hue=0.1),
#                                                  GroupRandomGrayscale(p=0.2),
#                                                  GroupGaussianBlur(p=0.0),
#                                                  GroupSolarization(p=0.0)])
#     else:
#         # Define augmentations for validation/test
#         unique = torchvision.transforms.Compose([GroupScale(scale_size),
#                                                  GroupCenterCrop(config.data.input_size)])

#     common = torchvision.transforms.Compose([Stack(roll=False),
#                                              ToTorchFormatTensor(div=True),
#                                              GroupNormalize(input_mean, input_std)])

#     return torchvision.transforms.Compose([unique, common])


# # Function to apply RandAugment
# def randAugment(transform_train, config):
#     print('Using RandAugment!')
    
#     # Initialize RandAugment with the correct parameters (N, M)
#     rand_augment = RandAugment(config.data.randaug.N, config.data.randaug.M)
    
#     # Add RandAugment to the transformation pipeline
#     transform_train.transforms.insert(0, GroupTransform(rand_augment))
    
#     return transform_train
