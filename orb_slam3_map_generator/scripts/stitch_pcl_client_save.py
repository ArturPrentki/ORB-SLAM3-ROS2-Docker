#!/usr/bin/env python3
import sys
import os
import struct
import rclpy
from rclpy.node import Node
from slam_msgs.srv import GetGlobalPointCloud

class GlobalPointCloudClient(Node):
    def __init__(self):
        super().__init__('global_point_cloud_client')
        self.client = self.create_client(GetGlobalPointCloud, 'trigger_global_cloud')
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Service "trigger_global_cloud" not available, waiting...')
        self.get_logger().info('Service "trigger_global_cloud" is available.')

    def send_request(self, request_params):
        """Send a request to the 'trigger_global_cloud' service."""
        req = GetGlobalPointCloud.Request()
        req.global_voxel_resolution = request_params.get('global_voxel_resolution', 0.1)
        req.local_voxel_resolution  = request_params.get('local_voxel_resolution', 0.05)
        req.z_thresh_max            = request_params.get('z_thresh_max', 1.5)
        req.get_grayscale           = request_params.get('get_grayscale', False)
        self.get_logger().info('Sending request to trigger_global_cloud service...')
        return self.client.call_async(req)

    def save_point_cloud(self, cloud_msg, output_path='global_point_cloud.pcd'):
        """
        Save a sensor_msgs/PointCloud2 message to a PCD file.
        Falls back to a plain XYZ text file if open3d is unavailable.
        """
        # --- parse the PointCloud2 fields ---
        field_names  = [f.name for f in cloud_msg.fields]
        field_offsets = {f.name: f.offset for f in cloud_msg.fields}
        point_step   = cloud_msg.point_step
        data         = cloud_msg.data
        num_points   = cloud_msg.width * cloud_msg.height

        has_rgb = 'rgb' in field_names or 'rgba' in field_names

        def extract_xyz(i):
            base = i * point_step
            x = struct.unpack_from('f', data, base + field_offsets['x'])[0]
            y = struct.unpack_from('f', data, base + field_offsets['y'])[0]
            z = struct.unpack_from('f', data, base + field_offsets['z'])[0]
            return x, y, z

        # --- try open3d first ---
        try:
            import open3d as o3d
            import numpy as np

            points = [extract_xyz(i) for i in range(num_points)]
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(np.array(points, dtype=np.float64))

            if has_rgb:
                rgb_key = 'rgb' if 'rgb' in field_names else 'rgba'
                colors = []
                for i in range(num_points):
                    base = i * point_step
                    packed = struct.unpack_from('I', data, base + field_offsets[rgb_key])[0]
                    r = ((packed >> 16) & 0xFF) / 255.0
                    g = ((packed >>  8) & 0xFF) / 255.0
                    b = ((packed      ) & 0xFF) / 255.0
                    colors.append([r, g, b])
                pcd.colors = o3d.utility.Vector3dVector(np.array(colors, dtype=np.float64))

            o3d.io.write_point_cloud(output_path, pcd)
            self.get_logger().info(f'Point cloud saved via open3d → {output_path} ({num_points} points)')

        except ImportError:
            # Fallback: write a plain XYZ (or XYZRGB) text file
            txt_path = os.path.splitext(output_path)[0] + '.xyz'
            with open(txt_path, 'w') as f:
                for i in range(num_points):
                    x, y, z = extract_xyz(i)
                    if has_rgb:
                        rgb_key = 'rgb' if 'rgb' in field_names else 'rgba'
                        base   = i * point_step
                        packed = struct.unpack_from('I', data, base + field_offsets[rgb_key])[0]
                        r = (packed >> 16) & 0xFF
                        g = (packed >>  8) & 0xFF
                        b = (packed       ) & 0xFF
                        f.write(f'{x} {y} {z} {r} {g} {b}\n')
                    else:
                        f.write(f'{x} {y} {z}\n')
            self.get_logger().info(
                f'open3d not found – point cloud saved as plain text → {txt_path} ({num_points} points)'
            )


def main(args=None):
    rclpy.init(args=args)
    client_node = GlobalPointCloudClient()

    # !!!!! EDIT THESE IF NEEDED !!!!!
    request_parameters = {
        'global_voxel_resolution': 0.05,
        'local_voxel_resolution':  0.05,
        'z_thresh_max':            0.8,
        'get_grayscale':           False
    }

    # !!!!! OUTPUT FILE PATH !!!!!
    output_file = 'global_point_cloud.pcd'

    future = client_node.send_request(request_parameters)

    while rclpy.ok():
        rclpy.spin_once(client_node)
        if future.done():
            try:
                response = future.result()
            except Exception as e:
                client_node.get_logger().error(f'Service call failed: {e}')
            else:
                if response.response:
                    client_node.get_logger().info('Global point cloud triggered successfully.')
                    # Save the returned point cloud
                    client_node.save_point_cloud(response.point_cloud, output_file)
                else:
                    client_node.get_logger().info('Failed to trigger global point cloud.')
            break

    client_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
