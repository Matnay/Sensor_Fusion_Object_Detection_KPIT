cmake_minimum_required(VERSION 3.10)
project(nuscenes2bag)

# ROS Noetic (Ubuntu 20.04). C++14 keeps PCL 1.10 happy; Filesystem.hpp falls
# back to boost::filesystem below C++17.
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# boost::asio::thread_pool needs Boost >= 1.66 (Noetic ships 1.71).
find_package(Boost 1.66 REQUIRED COMPONENTS filesystem program_options thread)

find_package(catkin REQUIRED COMPONENTS
  cv_bridge
  geometry_msgs
  message_generation
  nav_msgs
  pcl_conversions
  pcl_ros
  rosbag
  sensor_msgs
  std_msgs
  tf
)

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)
find_package(PCL REQUIRED COMPONENTS common io)

add_message_files(FILES RadarObject.msg RadarObjects.msg)
generate_messages(DEPENDENCIES geometry_msgs std_msgs)

catkin_package(
  INCLUDE_DIRS include thirdparty/json
  CATKIN_DEPENDS geometry_msgs message_runtime sensor_msgs std_msgs
)

include_directories(include)
include_directories(SYSTEM
  thirdparty/json
  ${catkin_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)

add_executable(${PROJECT_NAME}
  src/main.cpp
  src/EgoPoseConverter.cpp
  src/FileProgress.cpp
  src/ImageDirectoryConverter.cpp
  src/LidarDirectoryConverter.cpp
  src/LidarDirectoryConverterXYZIR.cpp
  src/MetaData.cpp
  src/MetaDataReader.cpp
  src/NuScenes2Bag.cpp
  src/RadarDirectoryConverter.cpp
  src/SceneConverter.cpp
  src/utils.cpp
)

target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra)
target_compile_definitions(${PROJECT_NAME} PRIVATE CMAKE_CXX_STANDARD=${CMAKE_CXX_STANDARD})

add_dependencies(${PROJECT_NAME}
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(${PROJECT_NAME}
  ${catkin_LIBRARIES}
  ${Boost_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${PCL_COMMON_LIBRARIES}
  ${PCL_IO_LIBRARIES}
)

install(TARGETS ${PROJECT_NAME}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
  FILES_MATCHING PATTERN "*.hpp"
)
install(DIRECTORY thirdparty/json/
  DESTINATION ${CATKIN_GLOBAL_INCLUDE_DESTINATION}
)
