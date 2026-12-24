#!/usr/bin/env python3
"""Train the camera + LiDAR + radar fusion classifier.

Expected dataset layout (one image per modality per sample, same relative
path in every modality; the file extension may differ):

    DATA_ROOT/
      camera/{train,validation,test}/{car,pedestrian}/<sample>.jpg
      lidar/ {train,validation,test}/{car,pedestrian}/<sample>.jpg
      radar/ {train,validation,test}/{car,pedestrian}/<sample>.jpg

LiDAR and radar images are the BEV rasters published by lidar_bev_node and
radar_bev_node (save them from a bag, e.g. with image_view's
extract_images or a small rosbag script).

Example:
    python3 train_fusion.py --data-root data --epochs 10 \
        --output ../models/fusion/fusion.weights.h5
"""

import argparse
import datetime
import os
import sys

import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from multi_sensor_fusion import CLASS_NAMES  # noqa: E402
from multi_sensor_fusion.model import (IMG_SIZE, MODALITIES,  # noqa: E402
                                       build_fusion_model,
                                       compile_fusion_model)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def _index(directory):
    """Map 'class/stem' -> file path for every image under directory."""
    index = {}
    for cls in sorted(os.listdir(directory)):
        cls_dir = os.path.join(directory, cls)
        if not os.path.isdir(cls_dir):
            continue
        for name in os.listdir(cls_dir):
            stem, ext = os.path.splitext(name)
            if ext.lower() in IMAGE_EXTS:
                index[cls + "/" + stem] = os.path.join(cls_dir, name)
    return index


def paired_samples(data_root, split, modalities, class_names):
    """Return ({modality: [paths]}, [labels]) for samples present in all modalities."""
    indices = {m: _index(os.path.join(data_root, m, split)) for m in modalities}
    keys = sorted(set.intersection(*(set(i) for i in indices.values())))
    dropped = max(len(i) for i in indices.values()) - len(keys)
    if dropped:
        print("[%s] skipping %d samples missing from some modality"
              % (split, dropped))
    keys = [k for k in keys if k.split("/")[0] in class_names]
    if not keys:
        raise SystemExit("no paired samples for split %r under %s"
                         % (split, data_root))
    labels = [class_names.index(k.split("/")[0]) for k in keys]
    paths = {m: [indices[m][k] for k in keys] for m in modalities}
    return paths, labels


def _load(path):
    image = tf.io.decode_image(tf.io.read_file(path), channels=3,
                               expand_animations=False)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    return image  # float32, unscaled 0-255, RGB (matches the ROS node)


def make_dataset(paths, labels, batch_size, shuffle):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(labels), reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: ({m: _load(p[m]) for m in p},
                              tf.cast(y, tf.float32)),
                num_parallel_calls=tf.data.experimental.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--modalities", nargs="+", default=list(MODALITIES),
                        choices=MODALITIES)
    parser.add_argument("--class-names", nargs=2, default=list(CLASS_NAMES),
                        help="negative and positive class directory names")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output", default="fusion.weights.h5",
                        help="where to write the trained weights (.weights.h5)")
    parser.add_argument("--log-dir", default="logs/fit")
    args = parser.parse_args()

    splits = {}
    for split in ("train", "validation", "test"):
        paths, labels = paired_samples(args.data_root, split, args.modalities,
                                       args.class_names)
        print("[%s] %d samples" % (split, len(labels)))
        splits[split] = make_dataset(paths, labels, args.batch_size,
                                     shuffle=(split == "train"))

    model = compile_fusion_model(build_fusion_model(args.modalities),
                                 args.learning_rate)
    model.summary()

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    log_dir = os.path.join(args.log_dir,
                           datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(args.output, save_weights_only=True,
                                           save_best_only=True,
                                           monitor="val_loss", verbose=1),
        tf.keras.callbacks.TensorBoard(log_dir=log_dir),
    ]
    model.fit(splits["train"], validation_data=splits["validation"],
              epochs=args.epochs, callbacks=callbacks)

    model.load_weights(args.output)  # best checkpoint
    loss, acc = model.evaluate(splits["test"])
    print("test loss %.4f  test accuracy %.4f" % (loss, acc))
    print("weights saved to %s" % args.output)


if __name__ == "__main__":
    main()
