#ifndef DISTANCE_MEASUREMENT_H
#define DISTANCE_MEASUREMENT_H

#include <Eigen/Dense>
#include <vector>
#include <cmath>

class DistanceMeasurement
{
public:

    struct Result
    {
        double world_x;
        double world_y;
        double distance;
    };

    DistanceMeasurement(
        const Eigen::Matrix3d& K,
        const Eigen::Matrix4d& P,
        double camera_height = 0.5,
        double pitch_angle = 0.0,
        int image_height = 720);

    Result calculateDistance(
        double u,
        double v,
        double w,
        double h);

private:

    Eigen::Matrix3d K_;   // 内参矩阵
    Eigen::Matrix3d K_inv_;

    Eigen::Matrix4d P_;   // 外参矩阵
    Eigen::Matrix4d P_inv_;

    double camera_height_;
    double pitch_angle_;
    int image_height_;

private:

    Eigen::Vector2d objectPointWorldPosition(
            double u,
            double v,
            double w,
            double h);
};

#endif