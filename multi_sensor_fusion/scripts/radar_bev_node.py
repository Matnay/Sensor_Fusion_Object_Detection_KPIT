#!/usr/bin/env python3
"""Publish a bird's-eye-view raster of the front radar as a sensor_msgs/Image.

Subscribes:  ~input  (nuscenes2bag/RadarObjects, default: /radar_front)
Publishes:   ~output (sensor_msgs/Image bgr8, default: /radar_image)
"""

import numpy as np
import rospy
from cv_bridge import CvBridge
from nuscenes2bag.msg import RadarObjects
from sensor_msgs.msg import Image

from multi_sensor_fusion.bev import radar_to_bev


class RadarBevNode:
    def __init__(self):
        self.size = rospy.get_param("~size", 600)
        self.pixels_per_metre = rospy.get_param("~pixels_per_metre", 2.5)
        self.lateral_offset = rospy.get_param("~lateral_offset", 120.0)
        self.forward_offset = rospy.get_param("~forward_offset", 2.0)
        self.rng = np.random.default_rng(rospy.get_param("~seed", 0))
        self.bridge = CvBridge()
        self.pub = rospy.Publisher(rospy.get_param("~output", "/radar_image"),
                                   Image, queue_size=1)
        self.sub = rospy.Subscriber(rospy.get_param("~input", "/radar_front"),
                                    RadarObjects, self.callback, queue_size=1)

    def callback(self, msg):
        points = np.array([(o.pose.x, o.pose.y) for o in msg.objects],
                          dtype=np.float64).reshape(-1, 2)
        image = radar_to_bev(points, self.pixels_per_metre,
                             self.lateral_offset, self.forward_offset,
                             size=self.size, rng=self.rng)
        out = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
        out.header = msg.header
        self.pub.publish(out)


if __name__ == "__main__":
    rospy.init_node("radar_bev")
    RadarBevNode()
    rospy.spin()
