#include "../detector/include/yolov11.h"
#include "OCSort.hpp"
#include "distance_measurement.hpp"
#include <Eigen/Dense>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <thread>
#include <atomic> 
#include <condition_variable>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

std::mutex queueMutex;
std::condition_variable cond;
std::queue<cv::Mat> frameQueue;
std::atomic<bool> finished{false};

// ----------- FPS parameters-----------
double displayFps = 0.0;        // 显示帧率
double inferenceFps = 0.0;      // 推理帧率
std::atomic<int> frameCount{0};
std::atomic<int> inferenceCount{0};

// ----------- Object Detection parameters--------
cv::Size size = cv::Size{640, 640};
int topk = 100;
float score_thres = 0.25f;
float iou_thres = 0.65f;

// ----------- Distance Measurement parameters---------
double camera_height = 0.5;             // 相机距离地面的安装高度(m)
double pitch_angle = 1 * M_PI / 180.0;  // 相机安装的俯仰角度，如果是水平的话，可以取一个极小的角度，防止除0
int image_height = 720;                 // 视频帧图像的高度

/**
@brief Convert Vector to Matrix
*/
Eigen::Matrix<float, Eigen::Dynamic, 6> Vector2Matrix(std::vector<std::vector<float>> data) {
    Eigen::Matrix<float, Eigen::Dynamic, 6> matrix(data.size(), data[0].size());
    for (int i = 0; i < data.size(); ++i)
        for (int j = 0; j < data[0].size(); ++j)
            matrix(i, j) = data[i][j];
    return matrix;
}

void processFrame(cv::Mat& frame, std::vector<Object>& output, 
                  ocsort::OCSort& tracker, DistanceMeasurement& distMeasure) {

    // 先画半透明背景
    cv::Mat overlay = frame.clone();
    cv::rectangle(overlay, cv::Point(10, 10), cv::Point(300, 110),
                  cv::Scalar(0, 0, 0), -1);
    cv::addWeighted(overlay, 0.6, frame, 0.4, 0, frame);

    // FPS 先画（Objects 数量后面再画）
    cv::putText(frame, cv::format("Display FPS: %.1f", displayFps),
                cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                cv::Scalar(0, 255, 255), 2);
    cv::putText(frame, cv::format("Inference FPS: %.1f", inferenceFps),
                cv::Point(20, 70), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                cv::Scalar(0, 255, 0), 2);

    // 交通类别过滤
    const std::set<int> TRAFFIC_CLASSES = {0, 1, 2, 3, 5, 7};  // person， bicycle, car, motorcycle, bus, trunk
    std::vector<std::vector<float>> data;

    for (size_t i = 0; i < output.size(); ++i) {
        Object obj = output[i];
        if (TRAFFIC_CLASSES.find(obj.label) == TRAFFIC_CLASSES.end()) continue;

        cv::Rect rect = obj.rect;
        float x1 = (float)rect.x;
        float y1 = (float)rect.y;
        float x2 = (float)(rect.x + rect.width);
        float y2 = (float)(rect.y + rect.height);
        data.push_back({ x1, y1, x2, y2, obj.prob, (float)obj.label });
    }

    cv::putText(frame, cv::format("Objects: %d", (int)data.size()),
                cv::Point(20, 100), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                cv::Scalar(255, 255, 0), 2);

    if (!data.empty()) {
        std::vector<Eigen::RowVectorXf> res = tracker.update(Vector2Matrix(data));
        for (auto& j : res) {
            int ID       = int(j[4]);
            int class_id = int(j[5]);
            const std::vector<unsigned int>& rgb = COLORS[class_id % COLORS.size()];
            cv::Scalar color(rgb[2], rgb[1], rgb[0]);

            float x1 = j[0], y1 = j[1], x2 = j[2], y2 = j[3];
            float bw = x2 - x1;
            float bh = y2 - y1;
            float u  = x1 + bw / 2.0f;
            float v  = y1 + bh / 2.0f;

            cv::rectangle(frame, cv::Rect(x1, y1, bw + 1, bh + 1), color, 2);

            DistanceMeasurement::Result dist = distMeasure.calculateDistance(u, v, bw, bh);

            std::string labelText = CLASS_NAMES[class_id] + cv::format(" ID:%d", ID);
            std::string distText  = (dist.distance > 0)
                                  ? cv::format("%.1fm", dist.distance)
                                  : "N/A";

            cv::putText(frame, labelText, cv::Point(x1, y1 - 18),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
            cv::putText(frame, distText, cv::Point(x1, y1 - 4),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        }
    }
}

void videoODThread(const std::string& videofile, YOLOv11* yolov11, ocsort::OCSort* tracker, DistanceMeasurement* distMeasure) {
    cv::VideoCapture capture(videofile);
    if (!capture.isOpened()) {
        std::cerr << "Error: Could not open video file: " << videofile << std::endl;
        finished = true;
        cond.notify_all();
        return;
    }

    std::vector<Object> output;
    cv::Mat frame;

    // 用于计算推理帧率
    auto inferenceTimer = std::chrono::high_resolution_clock::now();
    double inferenceElapsed = 0.0;

    while (true) {
        if (!capture.read(frame)) break;

        // 记录推理开始时间
        auto t_start = std::chrono::high_resolution_clock::now();

        // object detection
        // yolov11->copy_from_Mat(frame, size);
        yolov11->preprocessGPU(frame);
        yolov11->infer();
        output.clear();
        // yolov11->postprocess(output, score_thres, iou_thres, topk);
        yolov11->postprocessGPU(output, score_thres, iou_thres, topk);
      
        // object tracking
        processFrame(frame, output, *tracker, *distMeasure);

        // 记录推理结束时间
        auto t_end = std::chrono::high_resolution_clock::now();
        
        // 计算推理帧率
        inferenceCount++;
        inferenceElapsed += std::chrono::duration<double>(t_end - t_start).count();
        
        // 每秒更新一次推理帧率
        auto now = std::chrono::high_resolution_clock::now();
        double totalElapsed = std::chrono::duration<double>(now - inferenceTimer).count();
        
        if (totalElapsed >= 1.0) {
            inferenceFps = inferenceCount / totalElapsed;
            inferenceCount = 0;
            inferenceTimer = now;
            inferenceElapsed = 0.0;
        }

        {
            std::unique_lock<std::mutex> lock(queueMutex);
            frameQueue.push(frame.clone());
        }
        cond.notify_one();
    }

    finished = true;
    cond.notify_all();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <video_path> [save_video]" << std::endl;
        std::cerr << "  <video_path>  : path to input video file" << std::endl;
        std::cerr << "  [save_video]  : optional, 1 to save output video, 0 or omit to not save (default: 0)" << std::endl;
        std::cerr << "Example: ./yolov11_ocsort /path/to/video.mp4 1" << std::endl;
        return -1;
    }

    std::string videofile = argv[1];
    bool saveVideo = false;
    
    if (argc >= 3) {
        saveVideo = (std::stoi(argv[2]) == 1);
    }
    
    std::cout << "=====================================" << std::endl;
    std::cout << "YOLOv11 + OCSort Tracker" << std::endl;
    std::cout << "=====================================" << std::endl;
    std::cout << "Video file: " << videofile << std::endl;
    std::cout << "Save output: " << (saveVideo ? "Yes" : "No") << std::endl;

    // initiate VideoWriter
    cv::VideoWriter videoWriter;
    std::string outputPath = "output_video.mp4";

    // cuda
    cudaSetDevice(0);

    // ---------- model---------------
    std::cout << "\nInitializing YOLOv11 model..." << std::endl;
    std::unique_ptr<YOLOv11> yolov11(new YOLOv11("../weights/yolo11s.engine"));
    yolov11->make_pipe(true);
    std::cout << "YOLOv11 model loaded successfully." << std::endl;
    
    std::cout << "Initializing OCSort tracker..." << std::endl;
    ocsort::OCSort tracker = ocsort::OCSort(0, 50, 3, 0.3, 1, "giou", 0.45, true);
    std::cout << "OCSort tracker initialized successfully." << std::endl;

    // load camera parameters
    cv::FileStorage fs("../camera_params/camera_parameters.yaml", cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "Error: Could not open camera_parameters.yaml" << std::endl;
        return -1;
    }

    cv::Mat K_cv, P_cv;
    fs["K"] >> K_cv;
    fs["P"] >> P_cv;
    fs.release();

    Eigen::Matrix3d K;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            K(i, j) = K_cv.at<double>(i, j);

    Eigen::Matrix4d P;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            P(i, j) = P_cv.at<double>(i, j);

    DistanceMeasurement distMeasure(K, P, camera_height, pitch_angle, image_height);
    std::cout << "DistanceMeasurement initialized." << std::endl;

    if (saveVideo) {
        cv::VideoCapture tempCap(videofile);
        if (tempCap.isOpened()) {
            int frameWidth = static_cast<int>(tempCap.get(cv::CAP_PROP_FRAME_WIDTH));
            int frameHeight = static_cast<int>(tempCap.get(cv::CAP_PROP_FRAME_HEIGHT));
            double videoFps = tempCap.get(cv::CAP_PROP_FPS);
            tempCap.release();
            
            std::cout << "\nVideo properties:" << std::endl;
            std::cout << "  Resolution: " << frameWidth << "x" << frameHeight << std::endl;
            std::cout << "  FPS: " << videoFps << std::endl;
            
            // H.264 encoder
            int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
            videoWriter.open(outputPath, fourcc, videoFps, cv::Size(frameWidth, frameHeight));
            
            if (!videoWriter.isOpened()) {
                std::cerr << "Error: Could not open video writer for output file: " << outputPath << std::endl;
                return -1;
            }
            std::cout << "Output will be saved to: " << outputPath << std::endl;
        } else {
            std::cerr << "Error: Could not open video file to get properties" << std::endl;
            return -1;
        }
    }

    std::cout << "\n=====================================" << std::endl;
    std::cout << "Starting video processing..." << std::endl;
    std::cout << "Press ESC to stop." << std::endl;
    std::cout << "=====================================" << std::endl;

    std::thread videoThread(videoODThread, videofile, yolov11.get(), &tracker, &distMeasure);

    cv::Mat frame;
    int processedFrames = 0;
    
    // 用于计算显示帧率
    auto displayTimer = std::chrono::high_resolution_clock::now();
    
    while (true) {
        std::unique_lock<std::mutex> lock(queueMutex);
        cond.wait(lock, [] { return !frameQueue.empty() || finished; });

        if (!frameQueue.empty()) {
            frame = frameQueue.front();
            frameQueue.pop();
            lock.unlock();

            // save frame to video
            if (saveVideo && videoWriter.isOpened()) {
                videoWriter.write(frame);
            }

            cv::imshow("YOLOv11 + OCSORT", frame);
            processedFrames++;
            
            // 计算显示帧率
            frameCount++;
            auto now = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(now - displayTimer).count();
            
            if (elapsed >= 1.0) {
                displayFps = frameCount / elapsed;
                frameCount = 0;
                displayTimer = now;
                
                // 在控制台输出统计信息
                std::cout << "\rProcessed: " << processedFrames 
                          << " | Display FPS: " << std::fixed << std::setprecision(1) << displayFps
                          << " | Inference FPS: " << inferenceFps << std::flush;
            }
            
            if (cv::waitKey(1) == 27) {  // ESC key
                std::cout << "\n\nESC pressed, stopping..." << std::endl;
                finished = true;
                break;
            }
        } else if (finished) {
            break;
        }
    }

    videoThread.join();
    
    // release VideoWriter
    if (videoWriter.isOpened()) {
        videoWriter.release();
        std::cout << "\n=====================================" << std::endl;
        std::cout << "Video saved successfully!" << std::endl;
        std::cout << "  Output file: " << outputPath << std::endl;
        std::cout << "  Total frames: " << processedFrames << std::endl;
        std::cout << "=====================================" << std::endl;
    }
    
    std::cout << "\nProgram finished." << std::endl;
    return 0;
}