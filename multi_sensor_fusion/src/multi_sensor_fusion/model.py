"""Early-fusion CNN used by both the training script and the ROS node.

Each modality is a 150 x 150 x 3 image (the camera frame and the LiDAR and
radar BEV rasters). Every modality gets its own conv stem; the feature maps
are concatenated and classified by a shared conv/dense head. The single
output is a logit: > 0 means ``CLASS_NAMES[1]``, otherwise ``CLASS_NAMES[0]``.

Inputs are named after the modality, so feed the model a dict
(``{"camera": ..., "lidar": ..., "radar": ...}``) and ordering can never get
mixed up.
"""

import tensorflow as tf
from tensorflow.keras import layers

IMG_SIZE = 150
MODALITIES = ("camera", "lidar", "radar")


def _stem(inputs, name):
    x = layers.Conv2D(16, 3, padding="same", activation="relu",
                      name=name + "_conv")(inputs)
    return layers.MaxPooling2D(name=name + "_pool")(x)


def build_fusion_model(modalities=MODALITIES, img_size=IMG_SIZE):
    """Return an uncompiled Keras model over the given modalities."""
    modalities = tuple(modalities)
    unknown = set(modalities) - set(MODALITIES)
    if not modalities or unknown:
        raise ValueError("modalities must be a non-empty subset of %s, got %s"
                         % (MODALITIES, modalities))

    inputs = {m: tf.keras.Input(shape=(img_size, img_size, 3), name=m)
              for m in modalities}
    stems = [_stem(inputs[m], m) for m in modalities]
    x = layers.concatenate(stems) if len(stems) > 1 else stems[0]

    for filters in (32, 16, 64, 16):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    for units in (512, 256, 128):
        x = layers.Dense(units, activation="relu")(x)
    logit = layers.Dense(1, name="logit")(x)

    return tf.keras.Model(inputs=inputs, outputs=logit,
                          name="fusion_" + "_".join(modalities))


def compile_fusion_model(model, learning_rate=1e-3):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.BinaryAccuracy(threshold=0.0,
                                                 name="accuracy")],
    )
    return model
