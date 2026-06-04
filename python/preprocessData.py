import json
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import argparse


IMG_SIZE = 96           # training input size
FRAME_STEP = 0.5        # seconds between frames
MAX_FRAMES = 500        # limit to avoid excessive processing

# Frame extraction
def extract_frames(video_path, frame_step=FRAME_STEP, max_frames=MAX_FRAMES):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps * frame_step) if fps > 0 else 1
    frames = []
    timestamps = []
    frame_idx = 0
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            frame_resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB) / 255.0
            frames.append(frame_rgb.astype(np.float32))
            timestamps.append(frame_idx / fps)
        frame_idx += 1
    cap.release()
    return frames, timestamps

# Batch inference
def get_embeddings(model, frames):
    batch = np.stack(frames, axis=0)
    embeddings = model.predict(batch, verbose=0)
    return embeddings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--model", type=str, default="contrastive_encoder_video.h5", help="Path to trained encoder .h5")
    parser.add_argument("--output", type=str, default="preprocessed_data.json", help="Output JSON file")
    parser.add_argument("--frame_step", type=float, default=FRAME_STEP)
    parser.add_argument("--max_frames", type=int, default=MAX_FRAMES)
    args = parser.parse_args()

    # 1. Extract frames
    print(f"Extracting frames from {args.video} ...")
    frames, timestamps = extract_frames(args.video, args.frame_step, args.max_frames)
    print(f"Extracted {len(frames)} frames")

    # 2. Load contrastive encoder
    print(f"Loading model from {args.model} ...")
    model = load_model(args.model)
    print("Model loaded.")

    # 3. Compute embeddings
    print("Computing embeddings ...")
    embeddings = get_embeddings(model, frames)
    print(f"Embeddings shape: {embeddings.shape}")

    # 4. Prepare JSON
    output_data = {
        "video_file": os.path.basename(args.video),
        "num_frames": len(frames),
        "embedding_dim": embeddings.shape[1],
        "embeddings": embeddings.tolist(),   # list of lists
        "timestamps": timestamps,
        "params": {
            "frame_step": args.frame_step,
            "max_frames": args.max_frames
        }
    }

    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"Saved preprocessed data to {args.output}")

if __name__ == "__main__":
    main()