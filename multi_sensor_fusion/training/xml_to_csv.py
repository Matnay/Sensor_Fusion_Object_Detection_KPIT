#!/usr/bin/env python3
"""Convert LabelImg XML or VGG Image Annotator (VIA) JSON boxes to one CSV.

Examples:
    python3 xml_to_csv.py xml  images/train  annotations/train_labels.csv
    python3 xml_to_csv.py json via.json      annotations/train_labels.csv
"""

import argparse
import glob
import json
import os
import xml.etree.ElementTree as ET

import pandas as pd

COLUMNS = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]


def xml_rows(xml_dir):
    for xml_file in sorted(glob.glob(os.path.join(xml_dir, "*.xml"))):
        root = ET.parse(xml_file).getroot()
        size = root.find("size")
        width, height = int(size.find("width").text), int(size.find("height").text)
        for obj in root.findall("object"):
            box = obj.find("bndbox")
            yield (root.find("filename").text, width, height,
                   obj.find("name").text,
                   int(float(box.find("xmin").text)), int(float(box.find("ymin").text)),
                   int(float(box.find("xmax").text)), int(float(box.find("ymax").text)))


def via_rows(json_path):
    with open(json_path) as f:
        images = json.load(f)
    for entry in images.values():
        regions = entry["regions"]
        regions = regions.values() if isinstance(regions, dict) else regions
        for region in regions:
            shape = region["shape_attributes"]
            xmin, ymin = shape["x"], shape["y"]
            # VIA does not store the image size; generate_tfrecord.py reads it
            # from the image itself.
            yield (entry["filename"], 0, 0, region["region_attributes"]["class"],
                   xmin, ymin, xmin + shape["width"], ymin + shape["height"])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("type", choices=["xml", "json"],
                        help="LabelImg XML directory or VIA JSON file")
    parser.add_argument("input")
    parser.add_argument("output_csv")
    args = parser.parse_args()

    rows = xml_rows(args.input) if args.type == "xml" else via_rows(args.input)
    df = pd.DataFrame(list(rows), columns=COLUMNS)
    df.to_csv(args.output_csv, index=False)
    print("wrote %d boxes to %s" % (len(df), args.output_csv))


if __name__ == "__main__":
    main()
