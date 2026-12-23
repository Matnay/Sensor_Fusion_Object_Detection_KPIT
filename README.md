# Multi-Sensor Fusion Object Detection on ROS

Camera, LiDAR and radar fusion for object classification and detection on the
[nuScenes](https://www.nuscenes.org/) dataset, implemented on ROS Noetic with TensorFlow 2.

This is the code for the paper
[*Multi-sensor Fusion-Based Object Detection Implemented on ROS*](https://doi.org/10.1007/978-981-16-7996-4_40)
(Machine Learning and Autonomous Systems, Springer, 2022).

![Fusion output on a nuScenes scene](docs/media/fusion_demo.gif)

| Faster R-CNN detections on the LiDAR bird's-eye view | Front camera with LiDAR view |
| --- | --- |
| ![LiDAR BEV detection](docs/media/lidar_bev_detection.png) | ![Camera and LiDAR](docs/media/camera_lidar_view.png) |

A longer recording is in [docs/media/fusion_demo.mp4](docs/media/fusion_demo.mp4).

## How it works

```mermaid
flowchart LR
    DS[nuScenes] -->|nuscenes2bag| BAG[(rosbag)]
    BAG -->|/lidar_top| LB[lidar_bev_node]
    BAG -->|/radar_front| RB[radar_bev_node]
    BAG -->|/cam_front/raw| FC
    LB -->|/image_lidar| FC[fusion_classifier_node]
    RB -->|/radar_image| FC
    LB -->|/image_lidar| DET[lidar_detector_node]
    FC -->|/fusion/label| OUT1[car / pedestrian]
    DET -->|/lidar_detections| OUT2[2D boxes on BEV]
```

1. **`nuscenes2bag`** converts nuScenes scenes into ROS bags (camera images, LiDAR
   point clouds, radar objects, odometry and TF).
2. **`lidar_bev_node`** rasterises the top LiDAR into a 600 x 600 bird's-eye-view
   image (+/-10 m around the car, 30 px/m).
3. **`radar_bev_node`** rasterises the front radar into a 600 x 600 BEV image. Each
   return is also drawn with Gaussian jitter so the sparse radar image is denser.
4. **`fusion_classifier_node`** time-synchronises the front camera, LiDAR BEV and
   radar BEV images. It feeds them to an early-fusion CNN, which has one conv stem
   per modality, concatenated features and a shared head. The output is
   `car` or `pedestrian`.
5. **`lidar_detector_node`** runs a Faster R-CNN Inception v2 detector, trained on
   LiDAR BEV images, and publishes `vision_msgs/Detection2DArray` plus an
   annotated image.

## Repository layout

```
nuscenes2bag/           C++ nuScenes -> rosbag converter and RadarObject(s) messages
multi_sensor_fusion/
  scripts/              ROS nodes (BEV rasterisers, fusion classifier, detector)
  src/multi_sensor_fusion/  shared Python code: BEV projection, fusion model, label map
  training/             fusion training and detector dataset tools
  launch/               play_bag.launch, fusion.launch
  config/label_map.pbtxt
  models/
    faster_rcnn_inception_v2_lidar_bev/  trained detector (frozen graph, SavedModel, checkpoint)
    fusion/             put trained fusion weights here
  test/                 unit tests (no ROS needed)
docs/media/             result images and video
```

## Requirements

- Ubuntu 20.04 with [ROS Noetic](http://wiki.ros.org/noetic/Installation/Ubuntu)
- Python 3.8, TensorFlow 2.4 to 2.13 (a GPU is optional)
- Disk space for the nuScenes data. The
  [v1.0-mini split](https://www.nuscenes.org/nuscenes#download) is enough to try the pipeline.

## Installation

```bash
mkdir -p ~/catkin_ws/src && cd ~/catkin_ws/src
git clone https://github.com/Matnay/Sensor_Fusion_Object_Detection_KPIT.git
cd ~/catkin_ws
rosdep install --from-paths src --ignore-src -y
pip3 install -r src/Sensor_Fusion_Object_Detection_KPIT/multi_sensor_fusion/requirements.txt
catkin_make            # or: catkin build
source devel/setup.bash
```

## Usage

### 1. Convert nuScenes to bags

```bash
# one scene -> nuscenes_bags/61.bag
rosrun nuscenes2bag nuscenes2bag --scene_number 0061 \
    --dataroot /path/to/nuscenes --version v1.0-mini --out nuscenes_bags/

# every scene, 4 in parallel (finishing order is not by scene number)
rosrun nuscenes2bag nuscenes2bag --dataroot /path/to/nuscenes --out nuscenes_bags/ --jobs 4
```

`--dataroot` is the directory that contains `maps/`, `samples/` and `sweeps/`.
`--version` is the metadata sub-directory (default `v1.0-mini`).

### 2. Play a bag and run the pipeline

```bash
# terminal 1
roslaunch multi_sensor_fusion play_bag.launch bag:=$PWD/nuscenes_bags/61.bag

# terminal 2: BEV rasterisers + fusion classifier + detector
roslaunch multi_sensor_fusion fusion.launch weights:=/path/to/fusion.weights.h5

# only the BEV images and the detector (needs no fusion weights)
roslaunch multi_sensor_fusion fusion.launch classifier:=false
```

View the outputs with `rqt_image_view` (`/image_lidar`, `/radar_image`,
`/lidar_detections/image`) and with `rostopic echo /fusion/label`.

### Topics

| Node | Subscribes | Publishes |
| --- | --- | --- |
| `lidar_bev_node.py` | `/lidar_top` (PointCloud2) | `/image_lidar` (Image) |
| `radar_bev_node.py` | `/radar_front` (nuscenes2bag/RadarObjects) | `/radar_image` (Image) |
| `fusion_classifier_node.py` | `/cam_front/raw`, `/image_lidar`, `/radar_image` | `/fusion/label` (String) |
| `lidar_detector_node.py` | `/image_lidar` | `/lidar_detections` (vision_msgs/Detection2DArray), `/lidar_detections/image` |

All topic names, projection parameters and thresholds are private ROS
parameters (see the docstring at the top of each node).

## Training

### Fusion classifier

No pretrained fusion weights are included, so train them first. Save
matching camera, LiDAR BEV and radar BEV frames from the bags. Each sample
must have the same relative path in every modality:

```
data/
  camera/{train,validation,test}/{car,pedestrian}/<sample>.jpg
  lidar/ {train,validation,test}/{car,pedestrian}/<sample>.jpg
  radar/ {train,validation,test}/{car,pedestrian}/<sample>.jpg
```

```bash
cd multi_sensor_fusion/training
python3 train_fusion.py --data-root data --epochs 10 \
    --output ../models/fusion/fusion.weights.h5
# camera + LiDAR only:
python3 train_fusion.py --data-root data --modalities camera lidar --output cam_lidar.weights.h5
```

If you train on a subset of modalities, set the classifier node's
`~modalities` parameter to the same list.

### LiDAR BEV detector

The bundled detector was trained with the TensorFlow 1 Object Detection API
(`pipeline.config` is next to the model). To build a dataset for retraining:

```bash
cd multi_sensor_fusion/training
python3 xml_to_csv.py xml images/train annotations/train_labels.csv   # LabelImg XML
python3 generate_tfrecord.py --csv annotations/train_labels.csv --images images/train \
    --label-map ../config/label_map.pbtxt --output annotations/train.record
```

Then train with the Object Detection API's `model_main.py` (TF1) or
`model_main_tf2.py` (TF2, with a TF2 model-zoo config). Export a frozen graph
and point the detector's `~model_path` parameter at it.

> **Label map:** the original `label_map.pbtxt` was not committed with the
> model. `config/label_map.pbtxt` assumes `1 = car`, `2 = pedestrian`. Check this
> against your data.

## Tests

```bash
cd multi_sensor_fusion/test && python3 -m unittest
# or inside the workspace: catkin_make run_tests_multi_sensor_fusion
```

## Citation

```bibtex
@InProceedings{mathur2022multisensor,
  author    = {Mathur, Pranay and Kumar, Ravish and Jain, Rahul},
  editor    = {Chen, Joy Iong-Zong and Wang, Haoxiang and Du, Ke-Lin and Suma, V.},
  title     = {Multi-sensor Fusion-Based Object Detection Implemented on ROS},
  booktitle = {Machine Learning and Autonomous Systems},
  year      = {2022},
  publisher = {Springer Singapore},
  address   = {Singapore},
  pages     = {551--563},
  doi       = {10.1007/978-981-16-7996-4_40},
  isbn      = {978-981-16-7996-4}
}
```

## Acknowledgements

- `nuscenes2bag` is adapted from [clynamen/nuscenes2bag](https://github.com/clynamen/nuscenes2bag)
  (MIT) by [clynamen](https://github.com/clynamen) and [ChernoA](https://github.com/ChernoA).
- JSON parsing uses [nlohmann/json](https://github.com/nlohmann/json) (MIT).
- The detector was built with the
  [TensorFlow Object Detection API](https://github.com/tensorflow/models/tree/master/research/object_detection).

## Contact

Pranay Mathur: [matnay17@gmail.com](mailto:matnay17@gmail.com) ·
[LinkedIn](https://www.linkedin.com/in/pranay-mathur1998/)
