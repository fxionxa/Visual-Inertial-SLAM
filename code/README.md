This project implements a visual-inertial SLAM pipeline that estimates the trajectory of an IMU and reconstructs a 3D map of the environment using stereo vision. The system combines inertial measurements with visual feature observations through an Extended Kalman Filter (EKF).

The project is divided into three main parts:
1. IMU Localization via EKF Prediction  
2. Landmark Mapping via EKF Update  
3. Visual-Inertial SLAM (joint pose + landmark estimation)

main.py runs Parts 1, 3, and 4 for dataset 00-02
p3_utils.py has provided util functions for dataset loading, visualization, and SE(3) operations

data should be place in the data folder