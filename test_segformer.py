import time
import sys
from transformers import SegformerForSemanticSegmentation

print("Testing SegFormer b0 instantiation...")
sys.stdout.flush()

try:
    t0 = time.time()
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512",
        num_labels=1,
        ignore_mismatched_sizes=True
    )
    print(f"Success! Model created in {time.time() - t0:.2f} seconds.")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
except Exception as e:
    print(f"Error: {e}")
sys.stdout.flush()
