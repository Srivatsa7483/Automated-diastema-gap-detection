import os
from pathlib import Path

def find_parquet_files():
    search_roots = [
        Path("c:/Users/sanyu/OneDrive/Desktop"),
        Path("c:/Users/sanyu/Downloads"),
        Path("c:/Users/sanyu/.cache"),
        Path("c:/Users/sanyu/.gemini"),
        Path("c:/Users/sanyu")
    ]
    
    print("Searching for AlphaDent .parquet file...")
    found_files = []
    
    for root in search_roots:
        if not root.exists():
            continue
        print(f"Scanning: {root}")
        try:
            for p in root.rglob("*.parquet"):
                found_files.append(p)
                print(f"  [FOUND] {p} ({p.stat().st_size / (1024*1024):.2f} MB)")
        except Exception as e:
            print(f"  [Notice] Error scanning {root}: {e}")

    if not found_files:
        print("\n[!] No .parquet files found in searched roots.")
    else:
        print(f"\n[SUCCESS] Total .parquet files found: {len(found_files)}")

if __name__ == "__main__":
    find_parquet_files()
