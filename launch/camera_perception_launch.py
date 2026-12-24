"""Camera perception (needs CUDA and TensorRT).

    ros2 launch camera_perception camera_perception_launch.py                 # images from a bag or a running camera
    ros2 launch camera_perception camera_perception_launch.py use_zed:=true   # also starts the ZED driver

Defaults come from config/camera_perception.yaml; every parameter is also a launch argument.
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def default_parameters():
    path = os.path.join(get_package_share_directory('camera_perception'), 'config', 'camera_perception.yaml')
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)['/**']['ros__parameters']


def convert(text, default):
    return text.lower() == 'true' if isinstance(default, bool) else type(default)(text)


def launch_setup(context):
    def value(name, default):
        return convert(LaunchConfiguration(name).perform(context), default)

    parameters = {name: value(name, default) for name, default in default_parameters().items()}
    parameters['use_sim_time'] = value('use_sim_time', False)
    actions = [Node(package='camera_perception', executable='perception_node', output='screen', parameters=[parameters])]
    if value('use_zed', False):
        # Looked up here: the ZED packages are only needed with the camera
        zed_launch = os.path.join(get_package_share_directory('zed_wrapper'), 'launch', 'zed_camera.launch.py')
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(zed_launch),
                                                launch_arguments={'camera_model': 'zed2i'}.items()))
    return actions


def generate_launch_description():
    arguments = {'use_zed': 'false', 'use_sim_time': 'false'}
    arguments.update({name: str(default) for name, default in default_parameters().items()})
    return LaunchDescription([DeclareLaunchArgument(name, default_value=default) for name, default in arguments.items()]
                             + [OpaqueFunction(function=launch_setup)])
