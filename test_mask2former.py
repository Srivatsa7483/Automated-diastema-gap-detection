import time
import sys
from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor

print("Testing Mask2Former instantiation...")
sys.stdout.flush()

try:
    t0 = time.time()
    # Using tiny variant for fast CPU initialization
    checkpoint = "facebook/mask2former-swin-tiny-coco-instance"
    processor = AutoImageProcessor.from_pretrained(checkpoint)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(checkpoint)
    print(f"Success! Model created in {time.time() - t0:.2f} seconds.")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
except Exception as e:
    print(f"Error during Mask2Former instantiation: {e}")
sys.stdout.flush()
