import torch
import numpy as np
from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor

print("Testing Mask2Former training batch pass...")
checkpoint = "facebook/mask2former-swin-tiny-coco-instance"
processor = AutoImageProcessor.from_pretrained(checkpoint)
model = Mask2FormerForUniversalSegmentation.from_pretrained(checkpoint)

# Synthetic image (256x256)
img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
# Left and Right instance masks
mask_L = np.zeros((256, 256), dtype=np.uint8)
mask_L[50:150, 50:100] = 1
mask_R = np.zeros((256, 256), dtype=np.uint8)
mask_R[50:150, 150:200] = 1

mask_labels = [torch.from_numpy(mask_L).float(), torch.from_numpy(mask_R).float()]
class_labels = torch.tensor([0, 0]) # COCO class index for tooth/person, we can use 0

# Process inputs
inputs = processor(images=[img], return_tensors="pt")
inputs["mask_labels"] = [torch.stack(mask_labels)]
inputs["class_labels"] = [class_labels]

print("Inputs shape:", inputs["pixel_values"].shape)
print("Mask labels shape:", inputs["mask_labels"][0].shape)

# Run forward pass
outputs = model(**inputs)
loss = outputs.loss
print("Loss:", loss.item())

# Run backward pass
loss.backward()
print("Backward pass successful!")
