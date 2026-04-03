"""
Download a sample car-crash / accident video for testing AURA.

Sources (all free / open-license):
  1. Pexels stock video — dashcam-style traffic footage
  2. Intel sample videos — car detection (fallback)

Usage:
    python download_test_video.py
"""

import urllib.request
import os
import sys


# ── Video sources (tried in order) ──────────────────────────
SOURCES = [
    {
        "name": "Pexels – traffic dashcam clip",
        "url": "https://videos.pexels.com/video-files/2053100/2053100-sd_640_360_30fps.mp4",
    },
    {
        "name": "Pexels – busy road traffic",
        "url": "https://videos.pexels.com/video-files/855029/855029-sd_640_360_24fps.mp4",
    },
    {
        "name": "Intel open-source – car detection (CC-BY-4.0)",
        "url": "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4",
    },
    {
        "name": "Intel open-source – person-bicycle-car (CC-BY-4.0)",
        "url": "https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4",
    },
]


def _progress(downloaded: int, total: int):
    if total > 0:
        pct = downloaded / total * 100
        mb = downloaded / 1024 / 1024
        bar = "#" * int(pct / 5) + "-" * (20 - int(pct / 5))
        print(f"\r  [{bar}] {pct:5.1f}%  ({mb:.1f} MB)", end="", flush=True)


def download_video(dest_name: str = "test_video.mp4", force: bool = False):
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    dest = os.path.join(data_dir, dest_name)

    if not force and os.path.exists(dest) and os.path.getsize(dest) > 100_000:
        size_mb = os.path.getsize(dest) / 1024 / 1024
        print(f"[OK] Video already exists: {dest} ({size_mb:.1f} MB)")
        return dest

    for src in SOURCES:
        print(f"\n>> Trying: {src['name']}")
        print(f"   URL:  {src['url']}")
        try:
            req = urllib.request.Request(
                src["url"],
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                downloaded = 0
                block = 65536
                with open(dest, "wb") as f:
                    while True:
                        chunk = resp.read(block)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        _progress(downloaded, total)

            size = os.path.getsize(dest)
            if size > 100_000:
                print(f"\n[OK] Downloaded: {dest} ({size / 1024 / 1024:.1f} MB)")
                return dest
            else:
                print(f"\n   File too small ({size} bytes), trying next source...")
                os.remove(dest)

        except Exception as e:
            print(f"\n   Error: {e}")
            if os.path.exists(dest):
                os.remove(dest)

    print("\n[FAILED] Could not download any video automatically.")
    print("Please download a car crash / traffic video manually and save as:")
    print(f"  {dest}")
    return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download test video for AURA")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    parser.add_argument("--output", type=str, default="test_video.mp4", help="Output filename")
    args = parser.parse_args()

    result = download_video(dest_name=args.output, force=args.force)
    if result:
        print(f"\nReady! Run AURA with:")
        print(f"  python main.py --source {result}")
    else:
        sys.exit(1)
