import os
from pathlib import Path

def search_directory(path: Path):
    if not path.exists():
        return
    print(f"Searching in {path}...")
    try:
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.endswith(".parquet") or "alphadent" in file.lower():
                    full_path = Path(root) / file
                    print(f"  [FOUND] {full_path} ({full_path.stat().st_size / (1024*1024):.2f} MB)")
    except Exception as e:
        print(f"  Error reading {path}: {e}")

if __name__ == "__main__":
    targets = [
        Path("C:/Users/sanyu/.cache/huggingface"),
        Path("C:/Users/sanyu/Downloads"),
        Path("C:/Users/sanyu/OneDrive/Desktop"),
        Path("C:/Users/sanyu/.cache"),
        Path("C:/Users/sanyu/data")
    ]
    for target in targets:
        search_directory(target)
