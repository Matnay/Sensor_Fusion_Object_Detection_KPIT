cmake_minimum_required(VERSION 3.10)
project(multi_sensor_fusion)

find_package(catkin REQUIRED)

catkin_python_setup()
catkin_package()

catkin_install_python(PROGRAMS
  scripts/fusion_classifier_node.py
  scripts/lidar_bev_node.py
  scripts/lidar_detector_node.py
  scripts/radar_bev_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch models
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test/test_bev.py)
  catkin_add_nosetests(test/test_label_map.py)
endif()
