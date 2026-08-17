"""
Coordinator Script for Retraining
Runs U-Net++, SegFormer, and Mask2Former training scripts sequentially on the augmented dataset (Experiment 7).
"""
import sys
import time
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()

def run_script(script_name):
    script_path = PROJECT_ROOT / script_name
    print("\n" + "=" * 60)
    print(f"  RUNNING SCRIPT: {script_name}")
    print("=" * 60)
    sys.stdout.flush()
    
    t0 = time.time()
    res = subprocess.run([sys.executable, str(script_path)], capture_output=False)
    duration = time.time() - t0
    
    if res.returncode == 0:
        print(f"  SUCCESS: {script_name} completed in {duration:.2f} seconds.")
    else:
        print(f"  FAILURE: {script_name} exited with code {res.returncode}.")
        sys.exit(res.returncode)
    sys.stdout.flush()

def main():
    start_time = time.time()
    
    run_script("train_unetpp_v3.py")
    run_script("train_segformer_v3.py")
    run_script("train_mask2former_v3.py")
    
    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"  ALL TRAINING SCRIPTS COMPLETED SUCCESSFULLY IN {total_time:.2f} seconds.")
    print("=" * 60)
    sys.stdout.flush()

if __name__ == "__main__":
    main()
