#!/usr/bin/env python3
"""Faster R-CNN (Inception v2) object detection on the LiDAR BEV image.

Runs the frozen TF1 graph in models/faster_rcnn_inception_v2_lidar_bev
through tf.compat.v1, so it works on TensorFlow 2.

Subscribes:  ~input       (sensor_msgs/Image, default: /image_lidar)
Publishes:   ~detections  (vision_msgs/Detection2DArray, default: /lidar_detections)
             ~annotated   (sensor_msgs/Image bgr8, default: /lidar_detections/image)

Parameters:
    ~model_path      frozen_inference_graph.pb (defaults to the bundled model)
    ~label_map       label_map.pbtxt (defaults to config/label_map.pbtxt)
    ~score_threshold minimum detection score (default 0.5)
    ~gpu_fraction    fraction of GPU memory TensorFlow may take (default 0.4)
"""

import os

import cv2
import rospkg
import rospy
import tensorflow as tf
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from vision_msgs.msg import (Detection2D, Detection2DArray,
                             ObjectHypothesisWithPose)

from multi_sensor_fusion.label_map import load_label_map

OUTPUTS = ("detection_boxes:0", "detection_scores:0",
           "detection_classes:0", "num_detections:0")


def load_frozen_graph(path):
    graph = tf.Graph()
    with graph.as_default():
        graph_def = tf.compat.v1.GraphDef()
        with tf.io.gfile.GFile(path, "rb") as f:
            graph_def.ParseFromString(f.read())
        tf.import_graph_def(graph_def, name="")
    return graph


class LidarDetectorNode:
    def __init__(self):
        pkg = rospkg.RosPack().get_path("multi_sensor_fusion")
        model_path = rospy.get_param("~model_path", os.path.join(
            pkg, "models", "faster_rcnn_inception_v2_lidar_bev",
            "frozen_inference_graph.pb"))
        label_map = rospy.get_param("~label_map", os.path.join(
            pkg, "config", "label_map.pbtxt"))
        self.labels = load_label_map(label_map)
        self.threshold = rospy.get_param("~score_threshold", 0.5)

        config = tf.compat.v1.ConfigProto()
        config.gpu_options.per_process_gpu_memory_fraction = \
            rospy.get_param("~gpu_fraction", 0.4)
        graph = load_frozen_graph(model_path)
        self.sess = tf.compat.v1.Session(graph=graph, config=config)
        self.image_tensor = graph.get_tensor_by_name("image_tensor:0")
        self.outputs = [graph.get_tensor_by_name(n) for n in OUTPUTS]
        rospy.loginfo("Loaded detector from %s", model_path)

        self.bridge = CvBridge()
        self.det_pub = rospy.Publisher(
            rospy.get_param("~detections", "/lidar_detections"),
            Detection2DArray, queue_size=1)
        self.img_pub = rospy.Publisher(
            rospy.get_param("~annotated", "/lidar_detections/image"),
            Image, queue_size=1)
        self.sub = rospy.Subscriber(rospy.get_param("~input", "/image_lidar"),
                                    Image, self.callback, queue_size=1,
                                    buff_size=2 ** 24)

    def callback(self, msg):
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        h, w = image.shape[:2]
        boxes, scores, classes, num = self.sess.run(
            self.outputs, feed_dict={self.image_tensor: image[None]})

        detections = Detection2DArray(header=msg.header)
        annotated = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        for i in range(int(num[0])):
            score = float(scores[0, i])
            if score < self.threshold:
                continue
            ymin, xmin, ymax, xmax = boxes[0, i] * [h, w, h, w]
            class_id = int(classes[0, i])
            name = self.labels.get(class_id, str(class_id))

            det = Detection2D(header=msg.header)
            det.results.append(ObjectHypothesisWithPose(id=class_id,
                                                        score=score))
            det.bbox.center.x = (xmin + xmax) / 2.0
            det.bbox.center.y = (ymin + ymax) / 2.0
            det.bbox.size_x = xmax - xmin
            det.bbox.size_y = ymax - ymin
            detections.detections.append(det)

            p1, p2 = (int(xmin), int(ymin)), (int(xmax), int(ymax))
            cv2.rectangle(annotated, p1, p2, (0, 255, 0), 2)
            cv2.putText(annotated, "%s %.2f" % (name, score),
                        (p1[0], max(p1[1] - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        self.det_pub.publish(detections)
        out = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
        out.header = msg.header
        self.img_pub.publish(out)


if __name__ == "__main__":
    rospy.init_node("lidar_detector")
    LidarDetectorNode()
    rospy.spin()
