import os
import clip
import torch.nn as nn
from datasets import Action_DATASETS
from torch.utils.data import DataLoader
from tqdm import tqdm
# import wandb
import argparse
import shutil
from pathlib import Path
import yaml
from dotmap import DotMap
import pprint
import numpy
from modules.Visual_Prompt import visual_prompt
from utils.Augmentation import get_augmentation
import torch
from utils.Text_Prompt import *
import numpy as np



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


def validate(epoch, val_loader, classes, device, model, fusion_model, config, num_text_aug):
    model.eval()
    fusion_model.eval()
    num = 0
    corr_1 = 0
    corr_5 = 0

    with torch.no_grad():
        text_inputs = classes.to(device)
        text_features = model.encode_text(text_inputs)
        for iii, (image, class_id) in enumerate(tqdm(val_loader)):
            image = image.view((-1, config.data.num_segments, 3) + image.size()[-2:])
            b, t, c, h, w = image.size()
            class_id = class_id.to(device)
            image_input = image.to(device).view(-1, c, h, w)
            image_features = model.encode_image(image_input).view(b, t, -1)
            image_features = fusion_model(image_features)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            similarity = (100.0 * image_features @ text_features.T)
            similarity = similarity.view(b, num_text_aug, -1).softmax(dim=-1)
            similarity = similarity.mean(dim=1, keepdim=False)
            values_1, indices_1 = similarity.topk(1, dim=-1)
            values_5, indices_5 = similarity.topk(5, dim=-1)
            num += b
            for i in range(b):
                if indices_1[i] == class_id[i]:
                    corr_1 += 1
                if class_id[i] in indices_5[i]:
                    corr_5 += 1 
    top1 = float(corr_1) / num * 100
    top5 = float(corr_5) / num * 100
    # wandb.log({"top1": top1})
    # wandb.log({"top5": top5})
    print('Epoch: [{}/{}]: Top1: {}, Top5: {}'.format(epoch, config.solver.epochs, top1, top5))
    return top1









# def validate(epoch, val_loader, classes, device, model, fusion_model, config, num_text_aug):
#     model.eval()
#     fusion_model.eval()
#     print(f"Classes Type: {type(classes)}")
#     print(f"Sample Class Entry: {classes[0]}")

#     # Convert classes to a list of strings if it's a tensor
   
#     predictions = []  # Store (label, confidence) pairs
#     predicted_labels = []
#     confidence_scores = []


#     with torch.no_grad():
#         text_inputs = classes.to(device)
#         text_features = model.encode_text(text_inputs)

#         for batch in tqdm(val_loader):
#             image = batch if isinstance(batch, torch.Tensor) else batch[0]
#             image = image.view((-1, config.data.num_segments, 3) + image.size()[-2:])
#             b, t, c, h, w = image.size()
#             image_input = image.to(device).view(-1, c, h, w)

#             # Compute Image Features
#             image_features = model.encode_image(image_input).view(b, t, -1)
#             image_features = fusion_model(image_features)
#             image_features /= image_features.norm(dim=-1, keepdim=True)
#             text_features /= text_features.norm(dim=-1, keepdim=True)

#             # Compute Similarity Scores
#             similarity = (100.0 * image_features @ text_features.T)
#             similarity = similarity.view(b, num_text_aug, -1).softmax(dim=-1)
#             similarity = similarity.mean(dim=1, keepdim=False)

#             # Get Top-1 Prediction
#             values_1, indices_1 = similarity.topk(1, dim=-1)
#             # print(values_1,indices_1)
#             # Convert Index to Label
#             # predicted_labels = [classes[idx.item()] for idx in indices_1.flatten()]
#             # confidence_scores = [val.item() for val in values_1.flatten()]
#             # predicted_labels = [classes[idx.item()] for idx in indices_1.flatten()]
#                         # Extract the first (top-1) predicted class index correctly
#     #         predicted_labels = [classes[indices_1[i].item()] for i in range(b)]
            
#     #         confidence_scores = [values_1[i].item() for i in range(b)]

#     #         # confidence_scores = values_1.squeeze().tolist()
#     #         # Store Predictions
#     #         predictions.extend(zip(predicted_labels, confidence_scores))

#     # return predictions  # Returns [(label, confidence), (label, confidence), ...]
#             predicted_indices = indices_1.squeeze().tolist()  # Convert to int index
#             if isinstance(predicted_indices, int):  # If only one prediction, convert to list
#                 predicted_indices = [predicted_indices]
#             confidence_scores = values_1.squeeze().tolist()  # Get confidence scores
#             if isinstance(confidence_scores, float):  # If single value, convert to list
#                 confidence_scores = [confidence_scores]
#             # Decode only the predicted class if needed
#             predicted_labels = []
#             for idx in predicted_indices:
#                 if isinstance(classes, torch.Tensor):
#                     predicted_class = classes[idx].cpu().numpy()  # Convert to NumPy array
#                     predicted_class = predicted_class.flatten().tolist()  # Ensure it's a flat list of integers
                    
#                     from clip.simple_tokenizer import SimpleTokenizer
#                     tokenizer = SimpleTokenizer()
                    
#                     if isinstance(predicted_class[0], list):  # If nested, flatten it
#                         predicted_class = [item for sublist in predicted_class for item in sublist]

#                     decoded_label = tokenizer.decode(predicted_class)  # Convert back to text
#                     predicted_labels.append(decoded_label)
#                 else:
#                     predicted_labels.append(classes[idx])  # If already text, append directly

#             # Print results
#             # for i in range(b):
#             #     print(f"Video {i + 1}: Predicted Action = {predicted_labels[i]}, Confidence = {confidence_scores[i]:.2f}")

#     return list(zip(predicted_labels, confidence_scores))  # Return results







def main():
    global args, best_prec1
    global global_step
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-cfg', default='')
    parser.add_argument('--log_time', default='')

    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    working_dir = os.path.join('./exp', config['network']['type'], config['network']['arch'], config['data']['dataset'],
                               args.log_time)
    # wandb.init(project=config['network']['type'],
    #            name='{}_{}_{}_{}'.format(args.log_time, config['network']['type'], config['network']['arch'],
    #                                      config['data']['dataset']))
    # wandb.init(mode="disabled")

    print('-' * 80)
    print(' ' * 20, "working dir: {}".format(working_dir))
    print('-' * 80)

    print('-' * 80)
    print(' ' * 30, "Config")
    pp = pprint.PrettyPrinter(indent=4)
    pp.pprint(config)
    print('-' * 80)

    config = DotMap(config)

    Path(working_dir).mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, working_dir)
    shutil.copy('test.py', working_dir)

    # Set device dynamically based on available hardware
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Automatically detect GPU or fall back to CPU

    # Load CLIP model (set jit=False for training)
    model, clip_state_dict = clip.load(config.network.arch, device=device, jit=False, tsm=config.network.tsm,
                                                   T=config.data.num_segments, dropout=config.network.drop_out,
                                                   emb_dropout=config.network.emb_dropout)

    transform_val = get_augmentation(False, config)

    fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, config.data.num_segments)

    model_text = TextCLIP(model)
    model_image = ImageCLIP(model)

    # Move models to correct device
    model_text = torch.nn.DataParallel(model_text).to(device)  
    model_image = torch.nn.DataParallel(model_image).to(device)  
    fusion_model = torch.nn.DataParallel(fusion_model).to(device)  

    # wandb.watch(model)
    # wandb.watch(fusion_model)

    val_data = Action_DATASETS(config.data.val_list, config.data.label_list, num_segments=config.data.num_segments,
                        image_tmpl=config.data.image_tmpl,
                        transform=transform_val, random_shift=config.random_shift,test_mode=True)
    val_loader = DataLoader(val_data, batch_size=config.data.batch_size, num_workers=config.data.workers, shuffle=False,
                            pin_memory=True, drop_last=True)  # Enable pin_memory for GPU, disabled for CPU

    # Ensure models are in float (GPU/CPU agnostic)
    model_text.float()
    model_image.float()

    start_epoch = config.solver.start_epoch

    if config.pretrain:
        if os.path.isfile(config.pretrain):
            print(("=> loading checkpoint '{}'".format(config.pretrain)))
            checkpoint = torch.load(config.pretrain, map_location=device)  # Load to the correct device
            model.load_state_dict(checkpoint['model_state_dict'])
            fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
            del checkpoint
        else:
            print(("=> no checkpoint found at '{}'".format(config.pretrain)))

    classes, num_text_aug, text_dict = text_prompt(val_data)

    best_prec1 = 0.0
    predictions = validate(start_epoch, val_loader, classes, device, model, fusion_model, config, num_text_aug)
    for i, (label, confidence) in enumerate(predictions):
        print(f"Video {i+1}: Predicted Action = {label}, Confidence = {confidence:.2f}")

if __name__ == '__main__':
    main()







# # Code for "ActionCLIP: ActionCLIP: A New Paradigm for Action Recognition"
# # arXiv:
# # Mengmeng Wang, Jiazheng Xing, Yong Liu

# import os
# import clip
# import torch.nn as nn
# from datasets import Action_DATASETS
# from torch.utils.data import DataLoader
# from tqdm import tqdm
# # import wandb
# import argparse
# import shutil
# from pathlib import Path
# import yaml
# from dotmap import DotMap
# import pprint
# import numpy
# from modules.Visual_Prompt import visual_prompt
# from utils.Augmentation import get_augmentation
# import torch
# from utils.Text_Prompt import *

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

# def validate(epoch, val_loader, classes, device, model, fusion_model, config, num_text_aug):
#     model.eval()
#     fusion_model.eval()
#     num = 0
#     corr_1 = 0
#     corr_5 = 0

#     with torch.no_grad():
#         text_inputs = classes.to(device)
#         text_features = model.encode_text(text_inputs)
#         for iii, (image, class_id) in enumerate(tqdm(val_loader)):
#             image = image.view((-1, config.data.num_segments, 3) + image.size()[-2:])
#             b, t, c, h, w = image.size()
#             class_id = class_id.to(device)
#             image_input = image.to(device).view(-1, c, h, w)
#             image_features = model.encode_image(image_input).view(b, t, -1)
#             image_features = fusion_model(image_features)
#             image_features /= image_features.norm(dim=-1, keepdim=True)
#             text_features /= text_features.norm(dim=-1, keepdim=True)
#             similarity = (100.0 * image_features @ text_features.T)
#             similarity = similarity.view(b, num_text_aug, -1).softmax(dim=-1)
#             similarity = similarity.mean(dim=1, keepdim=False)
#             values_1, indices_1 = similarity.topk(1, dim=-1)
#             values_5, indices_5 = similarity.topk(5, dim=-1)
#             num += b
#             for i in range(b):
#                 if indices_1[i] == class_id[i]:
#                     corr_1 += 1
#                 if class_id[i] in indices_5[i]:
#                     corr_5 += 1
#     top1 = float(corr_1) / num * 100
#     top5 = float(corr_5) / num * 100
#     # wandb.log({"top1": top1})
#     # wandb.log({"top5": top5})
#     print('Epoch: [{}/{}]: Top1: {}, Top5: {}'.format(epoch, config.solver.epochs, top1, top5))
#     return top1

# def main():
#     global args, best_prec1
#     global global_step
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--config', '-cfg', default='')
#     parser.add_argument('--log_time', default='')
#     args = parser.parse_args()

#     with open(args.config, 'r') as f:
#         config = yaml.load(f, Loader=yaml.FullLoader)
#     working_dir = os.path.join('./exp', config['network']['type'], config['network']['arch'], config['data']['dataset'],
#                                args.log_time)
#     # wandb.init(project=config['network']['type'],
#     #            name='{}_{}_{}_{}'.format(args.log_time, config['network']['type'], config['network']['arch'],
#     #                                      config['data']['dataset']))
#     print('-' * 80)
#     print(' ' * 20, "working dir: {}".format(working_dir))
#     print('-' * 80)

#     print('-' * 80)
#     print(' ' * 30, "Config")
#     pp = pprint.PrettyPrinter(indent=4)
#     pp.pprint(config)
#     print('-' * 80)

#     config = DotMap(config)

#     Path(working_dir).mkdir(parents=True, exist_ok=True)
#     shutil.copy(args.config, working_dir)
#     shutil.copy('test.py', working_dir)

#     device = "cuda" if torch.cuda.is_available() else "cpu"  # If using GPU then use mixed precision training.

#     model, clip_state_dict = clip.load(config.network.arch, device=device, jit=False, tsm=config.network.tsm,
#                                                    T=config.data.num_segments, dropout=config.network.drop_out,
#                                                    emb_dropout=config.network.emb_dropout)  # Must set jit=False for training  ViT-B/32

#     transform_val = get_augmentation(False, config)

#     fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, config.data.num_segments)

#     model_text = TextCLIP(model)
#     model_image = ImageCLIP(model)

#     model_text = torch.nn.DataParallel(model_text).cuda()
#     model_image = torch.nn.DataParallel(model_image).cuda()
#     fusion_model = torch.nn.DataParallel(fusion_model).cuda()
#     # wandb.watch(model)
#     # wandb.watch(fusion_model)

#     val_data = Action_DATASETS(config.data.val_list, config.data.label_list, num_segments=config.data.num_segments,
#                         image_tmpl=config.data.image_tmpl,
#                         transform=transform_val, random_shift=config.random_shift)
#     val_loader = DataLoader(val_data, batch_size=config.data.batch_size, num_workers=config.data.workers, shuffle=False,
#                             pin_memory=True, drop_last=True)

#     if device == "cpu":
#         model_text.float()
#         model_image.float()
#     else:
#         clip.model.convert_weights(model_text)  # Actually this line is unnecessary since clip by default already on float16
#         clip.model.convert_weights(model_image)

#     start_epoch = config.solver.start_epoch

#     if config.pretrain:
#         if os.path.isfile(config.pretrain):
#             print(("=> loading checkpoint '{}'".format(config.pretrain)))
#             checkpoint = torch.load(config.pretrain)
#             model.load_state_dict(checkpoint['model_state_dict'])
#             fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
#             del checkpoint
#         else:
#             print(("=> no checkpoint found at '{}'".format(config.pretrain)))

#     classes, num_text_aug, text_dict = text_prompt(val_data)

#     best_prec1 = 0.0
#     prec1 = validate(start_epoch, val_loader, classes, device, model, fusion_model, config, num_text_aug)

# if __name__ == '__main__':
#     main()







# Code for "ActionCLIP: ActionCLIP: A New Paradigm for Action Recognition"
# arXiv:
# Mengmeng Wang, Jiazheng Xing, Yong Liu

# import os
# import clip
# import torch.nn as nn
# from datasets import Action_DATASETS
# from torch.utils.data import DataLoader
# from tqdm import tqdm
# import wandb
# import argparse
# import shutil
# from pathlib import Path
# import yaml
# from dotmap import DotMap
# import pprint
# import numpy
# from modules.Visual_Prompt import visual_prompt
# from utils.Augmentation import get_augmentation
# import torch
# from utils.Text_Prompt import *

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

# def validate(epoch, val_loader, classes, device, model, fusion_model, config, num_text_aug):
#     model.eval()
#     fusion_model.eval()
#     num = 0
#     corr_1 = 0
#     corr_5 = 0

#     with torch.no_grad():
#         text_inputs = classes.to(device)
#         text_features = model.encode_text(text_inputs)
#         for iii, (image, class_id) in enumerate(tqdm(val_loader)):
#             image = image.view((-1, config.data.num_segments, 3) + image.size()[-2:])
#             b, t, c, h, w = image.size()
#             class_id = class_id.to(device)
#             image_input = image.to(device).view(-1, c, h, w)
#             image_features = model.encode_image(image_input).view(b, t, -1)
#             image_features = fusion_model(image_features)
#             image_features /= image_features.norm(dim=-1, keepdim=True)
#             text_features /= text_features.norm(dim=-1, keepdim=True)
#             similarity = (100.0 * image_features @ text_features.T)
#             similarity = similarity.view(b, num_text_aug, -1).softmax(dim=-1)
#             similarity = similarity.mean(dim=1, keepdim=False)
#             values_1, indices_1 = similarity.topk(1, dim=-1)
#             values_5, indices_5 = similarity.topk(5, dim=-1)
#             num += b
#             for i in range(b):
#                 if indices_1[i] == class_id[i]:
#                     corr_1 += 1
#                 if class_id[i] in indices_5[i]:
#                     corr_5 += 1
#     top1 = float(corr_1) / num * 100
#     top5 = float(corr_5) / num * 100
#     # wandb.log({"top1": top1})
#     # wandb.log({"top5": top5})
#     print('Epoch: [{}/{}]: Top1: {}, Top5: {}'.format(epoch, config.solver.epochs, top1, top5))
#     return top1

# def main():
#     global args, best_prec1
#     global global_step
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--config', '-cfg', default='')
#     parser.add_argument('--log_time', default='')
#     args = parser.parse_args()

#     with open(args.config, 'r') as f:
#         config = yaml.load(f, Loader=yaml.FullLoader)
#     working_dir = os.path.join('./exp', config['network']['type'], config['network']['arch'], config['data']['dataset'],
#                                args.log_time)
#     # # wandb.init(project=config['network']['type'],
#     #            name='{}_{}_{}_{}'.format(args.log_time, config['network']['type'], config['network']['arch'],
#     #                                      config['data']['dataset']))
#     print('-' * 80)
#     print(' ' * 20, "working dir: {}".format(working_dir))
#     print('-' * 80)

#     print('-' * 80)
#     print(' ' * 30, "Config")
#     pp = pprint.PrettyPrinter(indent=4)
#     pp.pprint(config)
#     print('-' * 80)

#     config = DotMap(config)

#     Path(working_dir).mkdir(parents=True, exist_ok=True)
#     shutil.copy(args.config, working_dir)
#     shutil.copy('test.py', working_dir)

#     device = "cuda" if torch.cuda.is_available() else "cpu"  # If using GPU then use mixed precision training.

#     model, clip_state_dict = clip.load(config.network.arch, device=device, jit=False, tsm=config.network.tsm,
#                                                    T=config.data.num_segments, dropout=config.network.drop_out,
#                                                    emb_dropout=config.network.emb_dropout)  # Must set jit=False for training  ViT-B/32

#     transform_val = get_augmentation(False, config)

#     fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, config.data.num_segments)

#     model_text = TextCLIP(model)
#     model_image = ImageCLIP(model)

#     model_text = torch.nn.DataParallel(model_text).cuda()
#     model_image = torch.nn.DataParallel(model_image).cuda()
#     fusion_model = torch.nn.DataParallel(fusion_model).cuda()
#     # wandb.watch(model)
#     # wandb.watch(fusion_model)

#     val_data = Action_DATASETS(config.data.val_list, config.data.label_list, num_segments=config.data.num_segments,
#                         image_tmpl=config.data.image_tmpl,
#                         transform=transform_val, random_shift=config.random_shift)
#     val_loader = DataLoader(val_data, batch_size=config.data.batch_size, num_workers=config.data.workers, shuffle=False,
#                             pin_memory=True, drop_last=True)

#     if device == "cpu":
#         model_text.float()
#         model_image.float()
#     else:
#         clip.model.convert_weights(
#             model_text)  # Actually this line is unnecessary since clip by default already on float16
#         clip.model.convert_weights(model_image)

#     start_epoch = config.solver.start_epoch

#     if config.pretrain:
#         if os.path.isfile(config.pretrain):
#             print(("=> loading checkpoint '{}'".format(config.pretrain)))
#             checkpoint = torch.load(config.pretrain)
#             model.load_state_dict(checkpoint['model_state_dict'])
#             fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
#             del checkpoint
#         else:
#             print(("=> no checkpoint found at '{}'".format(config.pretrain)))

#     classes, num_text_aug, text_dict = text_prompt(val_data)

#     best_prec1 = 0.0
#     prec1 = validate(start_epoch, val_loader, classes, device, model, fusion_model, config, num_text_aug)

# if __name__ == '__main__':
#     main()
