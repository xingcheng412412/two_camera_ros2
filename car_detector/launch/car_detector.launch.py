from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
import os

def generate_launch_description():
    model_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        '..', '5（复件）', 'best_openvino_model', 'best.xml'
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'model_path',
            default_value='/home/sun/ladar3-main/5（复件）/best_openvino_model/best.xml',
            description='OpenVINO 模型路径 (.xml)'
        ),
        DeclareLaunchArgument(
            'device',
            default_value='CPU',
            description='推理设备 (CPU / GPU)'
        ),
        DeclareLaunchArgument(
            'confidence_threshold',
            default_value='0.5',
            description='检测置信度阈值'
        ),

        Node(
            package='car_detector',
            executable='car_detector_node',
            name='car_detector',
            output='screen',
            parameters=[{
                'model_path':            LaunchConfiguration('model_path'),
                'device':                LaunchConfiguration('device'),
                'confidence_threshold':  LaunchConfiguration('confidence_threshold'),
                'nms_threshold':         0.5,
                'camera_fps':            30,
            }]
        ),
    ])
