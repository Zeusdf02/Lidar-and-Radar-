# LiDAR and Radar Projects

This repository contains sensor-analysis and sensor-fusion coursework using LiDAR, camera, and radar-related data.

## Projects

- **Influence of fog on sensors** (`Influence_of_on_the_sensors/`): scripts and visualizations for comparing sensor behaviour in fog and clear conditions.
- **Camera–LiDAR sensor fusion** (`Sensor_Fusion/`): KITTI-based object detection, LiDAR projection, point-cloud filtering/clustering, and evaluation experiments.

## Main tools

Python, NumPy, OpenCV, Matplotlib, scikit-learn (DBSCAN), and Ultralytics YOLO.

## Dataset and setup

The scripts currently contain local Windows dataset/output paths. Update the path constants to match your machine before running. The KITTI-derived datasets, raw point-cloud files, calibration files, labels, and pretrained YOLO weights are not included in this repository.

Install the commonly used dependencies:

```bash
pip install numpy opencv-python matplotlib scikit-learn ultralytics
```

Some scripts may require additional packages depending on the selected experiment.
