# Code for "ActionCLIP: ActionCLIP: A New Paradigm for Action Recognition"
# arXiv:
# Mengmeng Wang, Jiazheng Xing, Yong Liu

import torch
import clip

def text_prompt(data):
    text_aug = [f"a photo of action {{}}", f"a picture of action {{}}", f"Human action of {{}}", f"{{}}, an action",
                f"{{}} this is an action", f"{{}}, a video of action", f"Playing action of {{}}", f"{{}}",
                f"Playing a kind of action, {{}}", f"Doing a kind of action, {{}}", f"Look, the human is {{}}",
                f"Can you recognize the action of {{}}?", f"Video classification of {{}}", f"A video of {{}}",
                f"The man is {{}}", f"The woman is {{}}"]
    text_dict = {}
    num_text_aug = len(text_aug)

    for ii, txt in enumerate(text_aug):
        text_dict[ii] = torch.cat([clip.tokenize(txt.format(c)) for i, c in data.classes])

    classes = torch.cat([v for k, v in text_dict.items()])

    return classes, num_text_aug,text_dict











# import torch
# import clip

# def text_prompt(data):
#     class_prompts = {
#         "Burglary": [
#             "a video of a burglary in progress",
#             "a person breaking into a house",
#             "a scene showing unauthorized entry",
#             "someone committing a burglary",
#             "home invasion caught on camera"
#         ],
#         "Explosion": [
#             "a video of an explosion",
#             "a large blast happening in the scene",
#             "a sudden fiery explosion",
#             "an explosive event occurring",
#             "something blowing up in a video"
#         ],
#         "Fighting": [
#             "a video of two people fighting",
#             "a physical altercation between people",
#             "a street fight scene",
#             "people punching and hitting each other",
#             "a violent confrontation caught on camera"
#         ],
#         "NormalVideos": [
#             "a video of regular daily activity",
#             "normal surveillance footage",
#             "a scene with no unusual events",
#             "ordinary events happening in a place",
#             "nothing abnormal going on in this video"
#         ],
#         "RoadAccidents": [
#             "a car crash in the video",
#             "a road accident taking place",
#             "a collision on the street",
#             "a traffic accident scene",
#             "a vehicle hitting something on the road"
#         ],
#         "Robbery": [
#             "a robbery happening in the video",
#             "a person stealing with force",
#             "an armed person committing a robbery",
#             "someone robbing a store or person",
#             "a violent theft taking place"
#         ],
#         "Shooting": [
#             "a shooting incident caught on video",
#             "a person firing a gun",
#             "gunshots being fired in the video",
#             "a weapon being used to shoot",
#             "a dangerous shooting situation"
#         ],
#         "Shoplifting": [
#             "a person stealing from a store",
#             "a video of shoplifting behavior",
#             "someone hiding items and walking out",
#             "theft happening in a retail store",
#             "an individual committing shoplifting"
#         ],
#         "Stealing": [
#             "someone stealing something",
#             "a person taking an item unlawfully",
#             "a theft scene on camera",
#             "a video of someone committing theft",
#             "an act of stealing captured in video"
#         ]
#     }

#     text_dict = {}
#     for idx, class_name in enumerate(data.classes):
#         prompts = class_prompts[class_name]
#         for i, prompt in enumerate(prompts):
#             if i not in text_dict:
#                 text_dict[i] = []
#             text_dict[i].append(clip.tokenize(prompt))

#     for i in text_dict:
#         text_dict[i] = torch.cat(text_dict[i])

#     classes = torch.cat([v for k, v in text_dict.items()])
#     num_text_aug = len(text_dict)

#     return classes, num_text_aug, text_dict















# import torch
# import clip  # Ensure you have CLIP imported

# def text_prompt(data):
#     # Define a list of augmentations for the action descriptions
#     text_aug = [
#         f"a photo of action {{}}", f"a picture of action {{}}", f"Human action of {{}}", f"{{}}, an action",
#         f"{{}} this is an action", f"{{}}, a video of action", f"Playing action of {{}}", f"{{}}",
#         f"Playing a kind of action, {{}}", f"Doing a kind of action, {{}}", f"Look, the human is {{}}",
#         f"Can you recognize the action of {{}}?", f"Video classification of {{}}", f"A video of {{}}",
#         f"The man is {{}}", f"The woman is {{}}"
#     ]
    
#     # Dictionary to store tokenized text for each augmentation
#     text_dict = {}
#     num_text_aug = len(text_aug)

#     # Loop through each text augmentation template
#     for ii, txt in enumerate(text_aug):
#         # Tokenize each action class and concatenate them for each augmentation
#         text_dict[ii] = torch.cat([clip.tokenize(txt.format(c)) for c in data.classes])

#     # Concatenate all text augmentations into a single tensor (class tokens)
#     classes = torch.cat([v for k, v in text_dict.items()])

#     return classes, num_text_aug, text_dict
