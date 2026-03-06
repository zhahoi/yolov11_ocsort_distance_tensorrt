#include "distance_measurement.hpp"

DistanceMeasurement::DistanceMeasurement(
        const Eigen::Matrix3d& K,
        const Eigen::Matrix4d& P,
        double camera_height,
        double pitch_angle,
        int image_height)
{

    K_ = K;
    P_ = P;

    K_inv_ = K_.inverse();
    P_inv_ = P_.inverse();

    camera_height_ = camera_height;
    pitch_angle_ = pitch_angle;
    image_height_ = image_height;
}

DistanceMeasurement::Result DistanceMeasurement::calculateDistance(
        double u,
        double v,
        double w,
        double h)
{

    Eigen::Vector2d pos = objectPointWorldPosition(u, v, w, h);

    Result result;

    result.world_x = pos(0);
    result.world_y = pos(1);

    if(result.world_x <= 0)
    {
        result.distance = 0;
    }
    else
    {
        result.distance =
                std::sqrt(result.world_x * result.world_x +
                          result.world_y * result.world_y);
    }

    return result;
}

Eigen::Vector2d DistanceMeasurement::objectPointWorldPosition(
        double u,
        double v,
        double w,
        double h)
{

    double u1 = u;
    double v1 = v + h / 2.0;

    double fx = K_(0,0);
    double fy = K_(1,1);

    double angle_a = pitch_angle_;

    double angle_b = std::atan((v1 - image_height_ / 2.0) / fy);

    double angle_c = angle_b + angle_a;

    if (std::abs(std::sin(angle_c)) < 1e-6) {
        return Eigen::Vector2d(0.0, 0.0);
    }

    double depth =
            (camera_height_ / std::sin(angle_c))
            * std::cos(angle_b);

    if (depth <= 0 || std::isnan(depth) || std::isinf(depth)) {
        return Eigen::Vector2d(0.0, 0.0);
    }

    Eigen::Vector3d point_c(u1, v1, 1.0);

    Eigen::Vector3d camera_pos =
            K_inv_ * (depth * point_c);

    Eigen::Vector4d camera_h;

    camera_h << camera_pos(0),
                camera_pos(1),
                camera_pos(2),
                1.0;

    Eigen::Vector4d world_pos =
            P_inv_ * camera_h;

    Eigen::Vector2d result;

    result << world_pos(0),
              world_pos(1);

    return result;
}