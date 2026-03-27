#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <cv_bridge/cv_bridge.h>

#include <openvino/openvino.hpp>
#include <sl/Camera.hpp>
#include <opencv2/opencv.hpp>
#include <eigen3/Eigen/Dense>

#include <cmath>
#include <string>
#include <vector>

using namespace sl;

// 将图像填充为正方形（letterbox）
static void letterbox(const cv::Mat &source, cv::Mat &result)
{
    int col = source.cols;
    int row = source.rows;
    int _max = std::max(col, row);
    result = cv::Mat::zeros(_max, _max, CV_8UC3);
    source.copyTo(result(cv::Rect(0, 0, col, row)));
}

class CarDetectorNode : public rclcpp::Node
{
public:
    CarDetectorNode() : Node("car_detector")
    {
        // 声明参数
        this->declare_parameter("model_path",
            "/home/sun/ladar3-main/5（复件）/best_openvino_model/best.xml");
        this->declare_parameter("device", std::string("CPU"));
        this->declare_parameter("confidence_threshold", 0.5f);
        this->declare_parameter("nms_threshold", 0.5f);
        this->declare_parameter("camera_fps", 30);

        model_path_      = this->get_parameter("model_path").as_string();
        device_          = this->get_parameter("device").as_string();
        cof_threshold_   = (float)this->get_parameter("confidence_threshold").as_double();
        nms_threshold_   = (float)this->get_parameter("nms_threshold").as_double();
        camera_fps_      = this->get_parameter("camera_fps").as_int();

        // 发布话题
        image_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "car_detector/image_result", 10);
        point_pub_ = this->create_publisher<geometry_msgs::msg::PointStamped>(
            "car_detector/object_position", 10);

        // 初始化 ZED 相机
        if (!init_camera()) {
            RCLCPP_FATAL(this->get_logger(), "ZED 相机初始化失败，节点退出");
            rclcpp::shutdown();
            return;
        }

        // 初始化 OpenVINO
        if (!init_openvino()) {
            RCLCPP_FATAL(this->get_logger(), "OpenVINO 模型加载失败，节点退出");
            rclcpp::shutdown();
            return;
        }

        // 创建定时器，按相机帧率触发处理
        int period_ms = 1000 / camera_fps_;
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(period_ms),
            std::bind(&CarDetectorNode::process_frame, this));

        RCLCPP_INFO(this->get_logger(), "car_detector 节点启动成功");
        RCLCPP_INFO(this->get_logger(), "发布话题: car_detector/image_result, car_detector/object_position");
    }

    ~CarDetectorNode()
    {
        zed_.close();
        RCLCPP_INFO(this->get_logger(), "ZED 相机已关闭");
    }

private:
    bool init_camera()
    {
        InitParameters init_params;
        init_params.camera_resolution = RESOLUTION::AUTO;
        init_params.camera_fps = camera_fps_;

        auto state = zed_.open(init_params);
        if (state != ERROR_CODE::SUCCESS) {
            RCLCPP_ERROR(this->get_logger(), "ZED open 失败: %s",
                         toString(state).c_str());
            return false;
        }
        RCLCPP_INFO(this->get_logger(), "ZED 相机已打开");
        return true;
    }

    bool init_openvino()
    {
        try {
            ov::Core core;
            compiled_model_ = core.compile_model(model_path_, device_);
            infer_request_  = compiled_model_.create_infer_request();
            RCLCPP_INFO(this->get_logger(), "OpenVINO 模型加载成功: %s", model_path_.c_str());
            return true;
        } catch (const std::exception &e) {
            RCLCPP_ERROR(this->get_logger(), "OpenVINO 加载失败: %s", e.what());
            return false;
        }
    }

    void process_frame()
    {
        // 抓取一帧
        if (zed_.grab() != ERROR_CODE::SUCCESS) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                                 "ZED grab 失败，跳过此帧");
            return;
        }

        sl::Mat sl_image, sl_depth, point_cloud;
        zed_.retrieveImage(sl_image, VIEW::LEFT);
        zed_.retrieveImage(sl_depth, VIEW::DEPTH);   // 深度伪彩色图
        zed_.retrieveMeasure(point_cloud, MEASURE::XYZRGBA);

        // sl::Mat → cv::Mat
        cv::Mat img(sl_image.getHeight(), sl_image.getWidth(),
                    CV_8UC4, sl_image.getPtr<sl::uchar1>());
        cv::cvtColor(img, img, cv::COLOR_BGRA2BGR);

        // Letterbox 预处理
        cv::Mat letterbox_img;
        letterbox(img, letterbox_img);
        float scale = letterbox_img.size[0] / 640.0f;
        cv::Mat blob = cv::dnn::blobFromImage(
            letterbox_img, 1.0 / 255.0, cv::Size(640, 640), cv::Scalar(), true);

        // 推理
        auto input_port = compiled_model_.input();
        ov::Tensor input_tensor(
            input_port.get_element_type(), input_port.get_shape(), blob.ptr(0));
        infer_request_.set_input_tensor(input_tensor);
        infer_request_.infer();

        auto output       = infer_request_.get_output_tensor(0);
        auto output_shape = output.get_shape();
        float *data       = output.data<float>();

        cv::Mat output_buffer(output_shape[1], output_shape[2], CV_32F, data);
        cv::transpose(output_buffer, output_buffer); // [8400, 5+]

        cv::Mat dst = img.clone();
        std::vector<float>             class_scores;
        std::vector<cv::Rect>          boxes;
        std::vector<std::vector<float>> center_points_list;

        for (int i = 0; i < output_buffer.rows; i++) {
            float score = output_buffer.at<float>(i, 4);
            if (score > cof_threshold_) {
                float cx = output_buffer.at<float>(i, 0);
                float cy = output_buffer.at<float>(i, 1);
                float w  = output_buffer.at<float>(i, 2);
                float h  = output_buffer.at<float>(i, 3);

                int left   = (int)((cx - 0.5f * w) * scale);
                int top    = (int)((cy - 0.5f * h) * scale);
                int width  = (int)(w * scale);
                int height = (int)(h * scale);

                int cx_px = left + width / 2;
                int cy_px = top  + height / 2;

                class_scores.push_back(score);
                boxes.push_back(cv::Rect(left, top, width, height));
                center_points_list.push_back({(float)cx_px, (float)cy_px});
            }
        }

        // NMS
        std::vector<int> indices;
        if (!boxes.empty()) {
            cv::dnn::NMSBoxes(boxes, class_scores, cof_threshold_, nms_threshold_, indices);
        }

        auto now = this->get_clock()->now();

        for (size_t i = 0; i < indices.size(); i++) {
            int idx = indices[i];

            // 绘制边界框
            cv::rectangle(dst, boxes[idx], cv::Scalar(0, 0, 255), 2);
            std::string label = "car:" + std::to_string(class_scores[idx]).substr(0, 4);
            cv::putText(dst, label,
                        cv::Point(boxes[idx].tl().x, boxes[idx].tl().y - 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);

            // 中心点
            int px = (int)center_points_list[idx][0];
            int py = (int)center_points_list[idx][1];
            cv::circle(dst, cv::Point(px, py), 5, cv::Scalar(0, 255, 0), -1);

            // 从点云获取 3D 坐标
            sl::float4 pc_val;
            point_cloud.getValue(px, py, &pc_val);

            if (std::isfinite(pc_val.z)) {
                float dist = std::sqrt(pc_val.x * pc_val.x +
                                       pc_val.y * pc_val.y +
                                       pc_val.z * pc_val.z) / 1000.0f;

                RCLCPP_INFO(this->get_logger(),
                            "检测到车辆 [%zu]: 距离 %.2f m, 像素中心 (%d, %d)",
                            i, dist, px, py);

                // 发布 3D 位置（单位：米）
                geometry_msgs::msg::PointStamped pt_msg;
                pt_msg.header.stamp    = now;
                pt_msg.header.frame_id = "zed_left_camera_frame";
                pt_msg.point.x = pc_val.x / 1000.0;
                pt_msg.point.y = pc_val.y / 1000.0;
                pt_msg.point.z = pc_val.z / 1000.0;
                point_pub_->publish(pt_msg);
            } else {
                RCLCPP_WARN(this->get_logger(),
                            "点云在 (%d, %d) 处无效，无法计算距离", px, py);
            }
        }

        // 深度图显示
        cv::Mat depth_img(sl_depth.getHeight(), sl_depth.getWidth(),
                          CV_8UC4, sl_depth.getPtr<sl::uchar1>());
        cv::cvtColor(depth_img, depth_img, cv::COLOR_BGRA2BGR);

        // 显示画面
        cv::imshow("检测结果", dst);
        cv::imshow("深度图", depth_img);
        if (cv::waitKey(1) >= 0) {
            rclcpp::shutdown();
        }

        // 发布结果图像
        auto img_msg = cv_bridge::CvImage(
            std_msgs::msg::Header(), "bgr8", dst).toImageMsg();
        img_msg->header.stamp    = now;
        img_msg->header.frame_id = "zed_left_camera_frame";
        image_pub_->publish(*img_msg);
    }

    // ZED
    sl::Camera zed_;

    // OpenVINO
    std::string        model_path_;
    std::string        device_;
    ov::CompiledModel  compiled_model_;
    ov::InferRequest   infer_request_;

    // 参数
    float cof_threshold_;
    float nms_threshold_;
    int   camera_fps_;

    // ROS2
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr       image_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr point_pub_;
    rclcpp::TimerBase::SharedPtr                                 timer_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<CarDetectorNode>());
    rclcpp::shutdown();
    return 0;
}
