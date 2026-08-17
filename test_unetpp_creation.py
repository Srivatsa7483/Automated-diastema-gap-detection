import time
import sys
import segmentation_models_pytorch as smp

print("Starting model creation...")
sys.stdout.flush()

t0 = time.time()
model = smp.UnetPlusPlus(
    encoder_name="efficientnet-b2",
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None
)
print(f"Model created in {time.time() - t0:.2f} seconds.")
sys.stdout.flush()
