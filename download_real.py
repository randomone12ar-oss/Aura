import yt_dlp
import os

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(data_dir, exist_ok=True)
dest = os.path.join(data_dir, "real_crash_test.mp4")

ydl_opts = {
    'format': 'bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
    'outtmpl': dest,
    'noplaylist': True,
    'quiet': False
}

# Famous short dashcam crash video
url = "https://www.youtube.com/watch?v=hZJ6ZOfsVww" # "Dash cam captures car crash" (~20 seconds)

print(f"Downloading real crash from {url}...")
try:
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    print("[OK] Downloaded successfully!")
except Exception as e:
    print(f"[ERROR] {e}")
