#!/usr/bin/env python3
"""Publish a bird's-eye-view raster of the top LiDAR as a sensor_msgs/Image.

Subscribes:  ~input  (sensor_msgs/PointCloud2, default: /lidar_top)
Publishes:   ~output (sensor_msgs/Image bgr8, default: /image_lidar)
"""

import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, PointCloud2

from multi_sensor_fusion.bev import lidar_to_bev

FLOAT32 = 7  # sensor_msgs/PointField.FLOAT32


def cloud_to_xy(cloud):
    """Return an (N, 2) array of x, y from a PointCloud2 without a Python loop."""
    fields = {f.name: f for f in cloud.fields}
    dense = cloud.row_step == cloud.width * cloud.point_step
    if (not cloud.is_bigendian and dense and "x" in fields and "y" in fields
            and fields["x"].datatype == FLOAT32
            and fields["y"].datatype == FLOAT32):
        dtype = np.dtype({"names": ["x", "y"], "formats": ["<f4", "<f4"],
                          "offsets": [fields["x"].offset, fields["y"].offset],
                          "itemsize": cloud.point_step})
        arr = np.frombuffer(cloud.data, dtype=dtype,
                            count=cloud.width * cloud.height)
        return np.stack([arr["x"], arr["y"]], axis=1).astype(np.float64)
    return np.array(list(pc2.read_points(cloud, field_names=("x", "y"),
                                         skip_nans=True)),
                    dtype=np.float64).reshape(-1, 2)


class LidarBevNode:
    def __init__(self):
        self.extent = rospy.get_param("~extent", 10.0)
        self.pixels_per_metre = rospy.get_param("~pixels_per_metre", 30.0)
        self.size = rospy.get_param("~size", 600)
        self.bridge = CvBridge()
        self.pub = rospy.Publisher(rospy.get_param("~output", "/image_lidar"),
                                   Image, queue_size=1)
        self.sub = rospy.Subscriber(rospy.get_param("~input", "/lidar_top"),
                                    PointCloud2, self.callback, queue_size=1,
                                    buff_size=2 ** 24)

    def callback(self, cloud):
        image = lidar_to_bev(cloud_to_xy(cloud), self.extent, self.pixels_per_metre,
                             self.size)
        msg = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
        msg.header = cloud.header
        self.pub.publish(msg)


if __name__ == "__main__":
    rospy.init_node("lidar_bev")
    LidarBevNode()
    rospy.spin()
