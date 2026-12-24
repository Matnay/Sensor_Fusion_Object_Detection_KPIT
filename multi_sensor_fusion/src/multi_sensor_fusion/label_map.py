"""Minimal reader for TF Object Detection API ``label_map.pbtxt`` files.

Avoids a runtime dependency on the ``object_detection`` package.
"""

import re

_ITEM = re.compile(r"item\s*\{(.*?)\}", re.S)
_ID = re.compile(r"\bid\s*:\s*(\d+)")
_NAME = re.compile(r"\b(?:display_name|name)\s*:\s*['\"]([^'\"]+)['\"]")


def load_label_map(path):
    """Return ``{class_id: class_name}`` from a label map file."""
    with open(path) as f:
        text = f.read()
    labels = {}
    for body in _ITEM.findall(text):
        id_match, name_match = _ID.search(body), _NAME.search(body)
        if not id_match or not name_match:
            raise ValueError("malformed item in %s: %r" % (path, body))
        labels[int(id_match.group(1))] = name_match.group(1)
    if not labels:
        raise ValueError("no items found in label map %s" % path)
    return labels
