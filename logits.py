import os
import clip
import torch.nn as nn
from datasets import Action_DATASETS
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
import shutil
from pathlib import Path
import yaml
from dotmap import DotMap
import pprint
import numpy as np
from modules.Visual_Prompt import visual_prompt
from utils.Augmentation import get_augmentation
import torch
from utils.Text_Prompt import *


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
    all_logits = []
    all_preds = []
    all_gt = []

    with torch.no_grad():
        text_inputs = classes.to(device)
        text_features = model.encode_text(text_inputs)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        for iii, (image, class_id) in enumerate(tqdm(val_loader)):
            image = image.view((-1, config.data.num_segments, 3) + image.size()[-2:])
            b, t, c, h, w = image.size()
            class_id = class_id.to(device)
            image_input = image.to(device).view(-1, c, h, w)
            image_features = model.encode_image(image_input).view(b, t, -1)
            image_features = fusion_model(image_features)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            logits = (100.0 * image_features @ text_features.T)  # Raw similarity
            logits_soft = logits.view(b, num_text_aug, -1).softmax(dim=-1).mean(dim=1)

            values_1, indices_1 = logits_soft.topk(1, dim=-1)
            values_5, indices_5 = logits_soft.topk(5, dim=-1)

            all_logits.extend(logits.mean(dim=1).cpu())  # store raw logits (averaged over aug)
            all_preds.extend(indices_1.squeeze(1).tolist())
            all_gt.extend(class_id.tolist())

            num += b
            for i in range(b):
                if indices_1[i] == class_id[i]:
                    corr_1 += 1
                if class_id[i] in indices_5[i]:
                    corr_5 += 1

    top1 = float(corr_1) / num * 100
    top5 = float(corr_5) / num * 100
    print('Epoch: [{}/{}]: Top1: {:.2f}, Top5: {:.2f}'.format(epoch, config.solver.epochs, top1, top5))

    return top1, top5, all_logits, all_preds, all_gt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-cfg', default='')
    parser.add_argument('--log_time', default='')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    config = DotMap(config)

    working_dir = os.path.join('./exp', config.network.type, config.network.arch, config.data.dataset, args.log_time)
    Path(working_dir).mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, working_dir)
    shutil.copy('test.py', working_dir)

    print('-' * 80)
    print(' ' * 20, f"Working dir: {working_dir}")
    print(' ' * 30, "Config")
    pprint.PrettyPrinter(indent=4).pprint(config)
    print('-' * 80)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Load CLIP model
    model, clip_state_dict = clip.load(
        config.network.arch,
        device=device,
        jit=False,
        tsm=config.network.tsm,
        T=config.data.num_segments,
        dropout=config.network.drop_out,
        emb_dropout=config.network.emb_dropout
    )

    transform_val = get_augmentation(False, config)
    fusion_model = visual_prompt(config.network.sim_header, clip_state_dict, config.data.num_segments)

    model_text = TextCLIP(model)
    model_image = ImageCLIP(model)

    model_text = torch.nn.DataParallel(model_text).to(device)
    model_image = torch.nn.DataParallel(model_image).to(device)
    fusion_model = torch.nn.DataParallel(fusion_model).to(device)

    val_data = Action_DATASETS(
        config.data.val_list, config.data.label_list,
        num_segments=config.data.num_segments,
        image_tmpl=config.data.image_tmpl,
        transform=transform_val,
        random_shift=config.random_shift,
        test_mode=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=config.data.batch_size,
        num_workers=config.data.workers,
        shuffle=False,
        pin_memory=True,
        drop_last=True
    )

    model_text.float()
    model_image.float()

    if config.pretrain and os.path.isfile(config.pretrain):
        print("=> Loading checkpoint '{}'".format(config.pretrain))
        checkpoint = torch.load(config.pretrain, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        fusion_model.load_state_dict(checkpoint['fusion_model_state_dict'])
        del checkpoint
    else:
        print("=> No checkpoint found at '{}'".format(config.pretrain))

    classes, num_text_aug, text_dict = text_prompt(val_data)

    start_epoch = config.solver.start_epoch
    top1, top5, all_logits, all_preds, all_gt = validate(
        start_epoch, val_loader, classes, device, model, fusion_model, config, num_text_aug
    )

    # Print sample logits
    for i in range(min(5, len(all_logits))):
        print(f"\nVideo {i+1}")
        print(f"  Predicted class index: {all_preds[i]}")
        print(f"  Ground truth index:    {all_gt[i]}")
        print(f"  Logits: {all_logits[i].numpy()}")


if __name__ == '__main__':
    main()
