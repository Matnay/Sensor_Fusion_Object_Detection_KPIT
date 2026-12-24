#!/usr/bin/env python3
"""Build a TFRecord for the TF Object Detection API from a box CSV.

Class ids come from the label map, so they always match what the detector
is trained and evaluated with (id 0 is reserved for background).

Example:
    python3 generate_tfrecord.py --csv annotations/train_labels.csv \
        --images images/train --label-map ../config/label_map.pbtxt \
        --output annotations/train.record
"""

import argparse
import io
import os
import sys

import pandas as pd
import tensorflow as tf
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from multi_sensor_fusion.label_map import load_label_map  # noqa: E402


def _bytes(values):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=values))


def _floats(values):
    return tf.train.Feature(float_list=tf.train.FloatList(value=values))


def _ints(values):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=values))


def create_example(filename, boxes, image_dir, class_ids):
    with tf.io.gfile.GFile(os.path.join(image_dir, filename), "rb") as f:
        encoded = f.read()
    image = Image.open(io.BytesIO(encoded))
    width, height = image.size
    fmt = (image.format or os.path.splitext(filename)[1][1:]).lower()
    fmt = b"jpeg" if fmt in ("jpg", "jpeg") else fmt.encode()

    unknown = set(boxes["class"]) - set(class_ids)
    if unknown:
        raise SystemExit("%s: classes %s are not in the label map"
                         % (filename, sorted(unknown)))
    name = filename.encode("utf8")
    return tf.train.Example(features=tf.train.Features(feature={
        "image/height": _ints([height]),
        "image/width": _ints([width]),
        "image/filename": _bytes([name]),
        "image/source_id": _bytes([name]),
        "image/encoded": _bytes([encoded]),
        "image/format": _bytes([fmt]),
        "image/object/bbox/xmin": _floats((boxes["xmin"] / width).tolist()),
        "image/object/bbox/xmax": _floats((boxes["xmax"] / width).tolist()),
        "image/object/bbox/ymin": _floats((boxes["ymin"] / height).tolist()),
        "image/object/bbox/ymax": _floats((boxes["ymax"] / height).tolist()),
        "image/object/class/text": _bytes([c.encode("utf8") for c in boxes["class"]]),
        "image/object/class/label": _ints([class_ids[c] for c in boxes["class"]]),
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, help="output of xml_to_csv.py")
    parser.add_argument("--images", required=True, help="directory with the images")
    parser.add_argument("--label-map", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    class_ids = {name: i for i, name in load_label_map(args.label_map).items()}
    df = pd.read_csv(args.csv)
    count = 0
    with tf.io.TFRecordWriter(args.output) as writer:
        for filename, boxes in df.groupby("filename"):
            example = create_example(filename, boxes, args.images, class_ids)
            writer.write(example.SerializeToString())
            count += 1
    print("wrote %d images to %s" % (count, args.output))


if __name__ == "__main__":
    main()
