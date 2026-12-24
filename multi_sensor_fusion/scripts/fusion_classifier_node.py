#!/usr/bin/env python3
"""Classify the scene in front of the vehicle from camera + LiDAR + radar.

Subscribes (time-synchronised):
    ~camera (sensor_msgs/Image, default: /cam_front/raw)
    ~lidar  (sensor_msgs/Image, default: /image_lidar)  from lidar_bev_node
    ~radar  (sensor_msgs/Image, default: /radar_image)  from radar_bev_node
Publishes:
    ~label  (std_msgs/String, default: /fusion/label)

Parameters:
    ~weights     path to weights written by training/train_fusion.py (required)
    ~modalities  list of modalities the weights were trained on
                 (default: [camera, lidar, radar])
    ~class_names [negative, positive] class names (default: [car, pedestrian])
    ~slop        max time difference between synchronised messages (s)
"""

import os

import cv2
import message_filters
import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String

from multi_sensor_fusion import CLASS_NAMES
from multi_sensor_fusion.model import IMG_SIZE, build_fusion_model

DEFAULT_TOPICS = {
    "camera": "/cam_front/raw",
    "lidar": "/image_lidar",
    "radar": "/radar_image",
}


class FusionClassifierNode:
    def __init__(self):
        weights = os.path.expanduser(rospy.get_param("~weights", ""))
        if not weights or not os.path.exists(weights):
            raise rospy.ROSInitException(
                "~weights must point to a file produced by "
                "training/train_fusion.py (got %r)" % weights)
        self.modalities = tuple(rospy.get_param("~modalities",
                                                list(DEFAULT_TOPICS)))
        self.class_names = rospy.get_param("~class_names", list(CLASS_NAMES))

        self.model = build_fusion_model(self.modalities)
        self.model.load_weights(weights)
        rospy.loginfo("Loaded fusion model (%s) from %s",
                      ", ".join(self.modalities), weights)

        self.bridge = CvBridge()
        self.pub = rospy.Publisher(rospy.get_param("~label", "/fusion/label"),
                                   String, queue_size=1)
        subs = [message_filters.Subscriber(
                    rospy.get_param("~" + m, DEFAULT_TOPICS[m]), Image)
                for m in self.modalities]
        self.sync = message_filters.ApproximateTimeSynchronizer(
            subs, queue_size=10, slop=rospy.get_param("~slop", 0.1))
        self.sync.registerCallback(self.callback)

    def _prepare(self, msg):
        # Training images were loaded as RGB, unscaled 0-255 floats.
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE),
                           interpolation=cv2.INTER_AREA)
        return image.astype(np.float32)[None]

    def callback(self, *msgs):
        batch = {m: self._prepare(msg) for m, msg in zip(self.modalities, msgs)}
        logit = float(self.model(batch, training=False).numpy()[0, 0])
        label = self.class_names[int(logit > 0)]
        rospy.loginfo_throttle(1.0, "%s (logit %.2f)", label, logit)
        self.pub.publish(String(data=label))


if __name__ == "__main__":
    rospy.init_node("fusion_classifier")
    FusionClassifierNode()
    rospy.spin()
