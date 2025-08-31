import os
import cv2
import boto3
import numpy as np

# ---------- Config ----------
OUTPUT_BUCKET = "video-frames-output"
INTERVAL_SEC = 0.5          # frame every 0.5s
NEIGHBORS = 5               # frames to check around each timestamp
MIN_BLUR_VAR_HQ = 100.0     # HQ threshold
ALWAYS_SAVE_ONE = True

s3 = boto3.client("s3")

# ---------- Utils ----------
def lap_var(frame):
    """Return the Laplacian variance of a frame (measure of sharpness)"""
    return cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

def preprocess_for_text(frame):
    """Optional preprocessing for OCR / clarity. Can add denoise, contrast, etc."""
    return frame

def upload_and_delete(fpath, folder_name):
    """Upload a single frame to S3 and delete local file to free /tmp space"""
    fname = os.path.basename(fpath)
    key = f"{folder_name}/{fname}"
    s3.upload_file(fpath, OUTPUT_BUCKET, key, ExtraArgs={"ContentType": "image/png"})
    os.remove(fpath)

# ---------- Core ----------
def extract_frames_at_timestamps(video_path, video_name, interval_sec=INTERVAL_SEC, neighbors=NEIGHBORS):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Failed to open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_ms = int((total / fps) * 1000) if total > 0 else 0

    timestamps = list(range(0, duration_ms, int(interval_sec * 1000)))
    saved = 0
    folder_name = f"{video_name}_enhanced"
    out_dir = "/tmp/frames"
    os.makedirs(out_dir, exist_ok=True)

    for ts in timestamps:
        # Seek slightly earlier to account for neighbor frames
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, ts - 15))

        best_score, best_frame = -1.0, None
        for _ in range(neighbors):
            ret, frame = cap.read()
            if not ret:
                break
            score = lap_var(frame)
            if score > best_score:
                best_score, best_frame = score, frame

        if best_frame is None:
            continue

        quality = "hq" if best_score >= MIN_BLUR_VAR_HQ else "lq"
        if quality == "lq" and not ALWAYS_SAVE_ONE:
            continue

        frame = preprocess_for_text(best_frame)

        # Frame filename: video name + timestamp + variance + quality
        fname = f"{video_name}_t{ts:08d}_var{int(best_score)}_{quality}.png"
        fpath = os.path.join(out_dir, fname)

        # Save as PNG with minimal compression (highest quality)
        cv2.imwrite(fpath, frame, [cv2.IMWRITE_PNG_COMPRESSION, 0])

        # Upload and delete immediately
        upload_and_delete(fpath, folder_name)
        saved += 1

    cap.release()
    return saved

# ---------- Lambda Handler ----------
def lambda_handler(event, context):
    input_bucket = event['Records'][0]['s3']['bucket']['name']
    input_key = event['Records'][0]['s3']['object']['key']
    video_name = os.path.splitext(os.path.basename(input_key))[0]

    download_path = f"/tmp/{os.path.basename(input_key)}"
    s3.download_file(input_bucket, input_key, download_path)

    saved = extract_frames_at_timestamps(download_path, video_name)

    return {
        "statusCode": 200,
        "body": f"Extracted and uploaded {saved} frames to s3://{OUTPUT_BUCKET}/{video_name}_enhanced/"
    }
