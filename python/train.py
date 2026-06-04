import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os
import cv2
import glob
import random


# 1. Extract frames from all videos in a folder

def extract_frames(video_folder, output_dir="extracted_frames", frame_interval_sec=0.5):
    """
    Extract one frame every `frame_interval_sec` seconds from each video.
    Frames are saved as JPEG in output_dir/video_name/frame_XXXXXX.jpg
    Returns a dictionary: video_name -> list of frame file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    video_extensions = (".mp4", ".avi", ".mov", ".mkv")
    video_paths = []
    for ext in video_extensions:
        video_paths.extend(glob.glob(os.path.join(video_folder, f"*{ext}")))
        video_paths.extend(glob.glob(os.path.join(video_folder, f"*{ext.upper()}")))

    print(video_paths)

    frame_index = {}
    for vpath in video_paths:
        video_name = os.path.splitext(os.path.basename(vpath))[0]
        video_out_dir = os.path.join(output_dir, video_name)
        os.makedirs(video_out_dir, exist_ok=True)

        cap = cv2.VideoCapture(vpath)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps * frame_interval_sec)
        if frame_interval < 1:
            frame_interval = 1

        frame_paths = []
        frame_count = 0
        saved_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % frame_interval == 0:
                out_path = os.path.join(video_out_dir, f"frame_{saved_count:06d}.jpg")
                cv2.imwrite(out_path, frame)
                frame_paths.append(out_path)
                saved_count += 1
            frame_count += 1
        cap.release()
        print(f"Extracted {len(frame_paths)} frames from {video_name}")
        if len(frame_paths) >= 2:
            frame_index[video_name] = frame_paths
        else:
            print(f"  Skipping {video_name}: less than 2 frames")
    return frame_index


# 2. Augmentations

IMG_SIZE = 96

def random_crop_flip(image):
    crop_size = int(IMG_SIZE * 0.9)
    image = tf.image.random_crop(image, size=[crop_size, crop_size, 3])
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.image.random_flip_left_right(image)
    return image

def color_jitter(image, brightness=0.2, contrast=(0.8, 1.2),
                 saturation=(0.8, 1.2), hue=0.1):
    image = tf.image.random_brightness(image, max_delta=brightness)
    image = tf.image.random_contrast(image, lower=contrast[0], upper=contrast[1])
    image = tf.image.random_saturation(image, lower=saturation[0], upper=saturation[1])
    image = tf.image.random_hue(image, max_delta=hue)
    return tf.clip_by_value(image, 0.0, 1.0)

def augment(image):
    image = random_crop_flip(image)
    image = color_jitter(image)
    return image

def load_image(path):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32) / 255.0
    return image


# 3. Dataset that yields pairs from the video

def create_video_pair_dataset(frame_index, batch_size=64, shuffle_buffer=1000):
    """
    frame_index: dict {video_name: list_of_frame_paths}
    Yields batches of (anchor_batch, positive_batch) where each pair comes from the same video.
    """
    # Build a list of (video_name, list_of_paths) for videos with ≥2 frames
    video_items = [(name, paths) for name, paths in frame_index.items() if len(paths) >= 2]
    if not video_items:
        raise ValueError("No video with at least 2 frames found!")

    def generator():
        while True:
            # Randomly choose batch_size videos
            chosen_videos = random.choices(video_items, k=batch_size)
            anchor_paths = []
            positive_paths = []
            for _, paths in chosen_videos:
                # Pick two distinct frames from the same video
                idx1, idx2 = random.sample(range(len(paths)), 2)
                anchor_paths.append(paths[idx1])
                positive_paths.append(paths[idx2])
            yield anchor_paths, positive_paths

    output_signature = (
        tf.TensorSpec(shape=(batch_size,), dtype=tf.string),
        tf.TensorSpec(shape=(batch_size,), dtype=tf.string)
    )
    dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature)

    # Load, augment, and batch
    def load_and_augment(anchor_paths, positive_paths):
        # Load images
        def load_one(path):
            img = load_image(path)
            return augment(img)
        anchors = tf.map_fn(load_one, anchor_paths, fn_output_signature=tf.float32)
        positives = tf.map_fn(load_one, positive_paths, fn_output_signature=tf.float32)
        return anchors, positives

    dataset = dataset.map(load_and_augment, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


# 4. Encoder, loss, and model

def create_encoder(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, strides=2, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, strides=2, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, strides=2, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, 3, strides=2, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(64)(x)
    return keras.Model(inputs, outputs)

def info_nce_loss(embeddings, temperature=0.1):
    batch_size = tf.shape(embeddings)[0] // 2
    embeddings = tf.math.l2_normalize(embeddings, axis=1)
    similarity = tf.matmul(embeddings, embeddings, transpose_b=True)
    mask = tf.eye(batch_size * 2, dtype=tf.bool)
    similarity = tf.where(mask, -1e9, similarity)
    labels = tf.concat([tf.range(batch_size) + batch_size, tf.range(batch_size)], axis=0)
    loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=similarity / temperature)
    return tf.reduce_mean(loss)

class ContrastiveModel(keras.Model):
    def __init__(self, encoder, temperature=0.1):
        super().__init__()
        self.encoder = encoder
        self.temperature = temperature

    def call(self, inputs):
        z_i = self.encoder(inputs[0])
        z_j = self.encoder(inputs[1])
        return z_i, z_j

    def train_step(self, data):
        x_i, x_j = data
        with tf.GradientTape() as tape:
            z_i, z_j = self((x_i, x_j))
            embeddings = tf.concat([z_i, z_j], axis=0)
            loss = info_nce_loss(embeddings, self.temperature)
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        #print("loss:", loss)
        #tf.print("Batch loss:", loss)
        return {"loss": loss}


# 5. Main: extract frames, build dataset, train, save encoder

if __name__ == "__main__":
    VIDEO_FOLDER = "video"            # folder containing your .mp4/.avi files
    FRAME_OUTPUT_DIR = "extracted_frames"
    BATCH_SIZE = 64
    EPOCHS = 5

    # Extract frames (or load existing index)
    if not os.path.exists(FRAME_OUTPUT_DIR):
        frame_index = extract_frames(VIDEO_FOLDER, FRAME_OUTPUT_DIR, frame_interval_sec=0.5)
    else:
        # If frames already extracted, rebuild index from disk
        frame_index = {}
        for video_dir in glob.glob(os.path.join(FRAME_OUTPUT_DIR, "*")):
            if os.path.isdir(video_dir):
                video_name = os.path.basename(video_dir)
                frame_paths = sorted(glob.glob(os.path.join(video_dir, "*.jpg")))
                if len(frame_paths) >= 2:
                    frame_index[video_name] = frame_paths
        print(f"Loaded {len(frame_index)} videos from {FRAME_OUTPUT_DIR}")

    if len(frame_index) == 0:
        raise RuntimeError("No videos with at least 2 frames found. Check your video folder.")

    # Create dataset
    train_dataset = create_video_pair_dataset(frame_index, batch_size=BATCH_SIZE)
    train_dataset = train_dataset.repeat()

    # Model
    encoder = create_encoder()
    model = ContrastiveModel(encoder)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))

    # Steps per epoch
    total_pairs_per_epoch = sum(len(paths) * (len(paths)-1) for paths in frame_index.values())
    steps_per_epoch = max(1, total_pairs_per_epoch // BATCH_SIZE)
    print(f"Total possible pairs: {total_pairs_per_epoch}, steps per epoch: {steps_per_epoch}")

    history = model.fit(train_dataset, epochs=EPOCHS, steps_per_epoch=steps_per_epoch)
    print("Final epoch loss:", history.history['loss'][-1])

    # Save encoder
    encoder.save("contrastive_encoder_video.h5")
    print("Model saved: contrastive_encoder_video.h5")