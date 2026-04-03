"""
Download a sample traffic video for testing AURA.
Uses Intel's open-source sample videos (CC-BY-4.0 license).
"""

import urllib.request
import os
import sys


def download_video():
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)
    dest = os.path.join(data_dir, "test_video.mp4")

    if os.path.exists(dest) and os.path.getsize(dest) > 100000:
        size_mb = os.path.getsize(dest) / 1024 / 1024
        print(f"[OK] Video already exists: {dest} ({size_mb:.1f} MB)")
        return dest

    # Intel sample videos - car detection video (CC-BY-4.0)
    urls = [
        "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4",
        "https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4",
    ]

    for url in urls:
        print(f"Downloading from: {url}")
        print(f"Destination: {dest}")
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
            })
            with urllib.request.urlopen(req) as response:
                total = int(response.headers.get("Content-Length", 0))
                downloaded = 0
                block_size = 65536
                with open(dest, "wb") as f:
                    while True:
                        chunk = response.read(block_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = downloaded / total * 100
                            mb = downloaded / 1024 / 1024
                            print(f"\r  Progress: {pct:.0f}% ({mb:.1f} MB)", end="", flush=True)

            size = os.path.getsize(dest)
            if size > 100000:
                print(f"\n[OK] Downloaded successfully! ({size / 1024 / 1024:.1f} MB)")
                return dest
            else:
                print(f"\n  File too small ({size} bytes), trying next...")
                os.remove(dest)

        except Exception as e:
            print(f"\n  Error: {e}")
            if os.path.exists(dest):
                os.remove(dest)
            continue

    print("\n[FAILED] Could not download automatically.")
    print("Please download a traffic video manually and save as:")
    print(f"  {dest}")
    return None


if __name__ == "__main__":
    download_video()
