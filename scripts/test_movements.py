#!/usr/bin/env python3

"""
A ROS node to test robot grid movements with closed-loop control and visualization.
The robot executes a pre-defined sequence of actions, stopping if it detects an
obstacle or reaches a specified goal position.
"""

import rospy
import tf.transformations as tft
import math

from geometry_msgs.msg import Twist, PoseWithCovarianceStamped, Pose, Point
from sensor_msgs.msg import LaserScan
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA


def normalize_angle(angle):
    """Normalize an angle to the range [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class MovementTester:
    """Tests robot movement primitives with feedback control and RViz markers."""

    def __init__(self):
        rospy.init_node('movement_tester', anonymous=True)

        # === Test Configuration ===
        self.start_x = -1.5         # Initial robot x position (meters).
        self.start_y = 0.5         # Initial robot y position (meters).
        self.start_yaw = math.pi / 2 # Initial robot orientation (radians).

        # Specify goal by world coordinates with a success radius.
        self.goal_x = 1.3          # Target x position for the goal (meters).
        self.goal_y = 5.5           # Target y position for the goal (meters).
        self.goal_radius = 0.25      # Radius around goal point to consider 'reached' (meters).

        self.command_sequence = ['turn_right'] + ["forward"] * 6 + ['turn_left'] + ["forward"] * 20
        self.collision_distance = 0.25  # Abort if an obstacle is closer than this (meters).

        # === Grid and World Definition ===
        self.grid_world_origin_x = -4.0
        self.grid_world_origin_y = -1.0
        self.grid_world_width = 10.0
        self.grid_world_height = 8.0
        self.grid_cols = 20
        self.grid_rows = 16
        self.cell_width = self.grid_world_width / self.grid_cols
        self.cell_height = self.grid_world_height / self.grid_rows

        # === Robot Control Parameters ===
        self.linear_speed = 0.15        # Speed for moving forward (m/s).
        self.angular_speed = 0.5        # Max speed for turning (rad/s).
        self.forward_duration = self.cell_width / self.linear_speed
        self.heading_kp = 1.5           # Proportional gain for heading correction.
        self.angle_tolerance = 0.05     # Radian tolerance for completing a turn.

        # === ROS State Variables ===
        self.current_pose = None
        self.current_scan = None
        self.action_markers = MarkerArray()
        self.marker_id_counter = 0

        # === ROS Publishers and Subscribers ===
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.grid_pub = rospy.Publisher('/q_learning/grid', Marker, queue_size=1, latch=True)
        self.goal_marker_pub = rospy.Publisher('/q_learning/goal_marker', Marker, queue_size=1, latch=True)
        self.action_marker_pub = rospy.Publisher('/q_learning/action_markers', MarkerArray, queue_size=10)
        self.initial_pose_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=10)
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self.pose_callback)
        rospy.Subscriber('/scan', LaserScan, self.scan_callback)

        rospy.loginfo("Movement Tester node initialized.")
        self.publish_grid_visualization()
        self.publish_goal_marker() # Publish the goal marker on startup.

    def pose_callback(self, msg):
        self.current_pose = msg.pose.pose

    def scan_callback(self, msg):
        self.current_scan = msg

    def state_to_coords(self, state):
        """Converts grid cell (row, col) to the center world coordinates (x, y)."""
        row, col = state
        x = self.grid_world_origin_x + (col + 0.5) * self.cell_width
        y = self.grid_world_origin_y + (row + 0.5) * self.cell_height
        return x, y

    def coords_to_state(self, x, y):
        """Converts world coordinates (x, y) to grid cell (row, col)."""
        if not (self.grid_world_origin_x <= x < self.grid_world_origin_x + self.grid_world_width and
                self.grid_world_origin_y <= y < self.grid_world_origin_y + self.grid_world_height):
            return None # Coordinates are outside the defined grid.

        col = int((x - self.grid_world_origin_x) / self.cell_width)
        row = int((y - self.grid_world_origin_y) / self.cell_height)
        return row, col

    def get_yaw_from_pose(self, pose):
        """Extracts the yaw angle from a geometry_msgs/Pose."""
        q = pose.orientation
        return tft.euler_from_quaternion([q.x, q.y, q.z, q.w])[2]

    def check_for_obstacles(self):
        """Checks for obstacles within a 30-degree cone in front of the robot."""
        if self.current_scan is None:
            return False
        try:
            angle_per_index = self.current_scan.angle_increment
            if angle_per_index == 0: return False

            # Calculate indices for a +/- 15 degree frontal cone.
            view_angle_rad = math.radians(30)
            indices_per_side = int((view_angle_rad / 2) / angle_per_index)

            # Combine ranges from the front (index 0) and wrapping around the array.
            slice1 = self.current_scan.ranges[0:indices_per_side + 1]
            slice2 = self.current_scan.ranges[-indices_per_side:]
            frontal_ranges = [r for r in (slice1 + slice2) if math.isfinite(r) and r > 0]

            if frontal_ranges and min(frontal_ranges) < self.collision_distance:
                rospy.logerr("Obstacle detected ahead! Aborting sequence.")
                return True
        except (AttributeError, IndexError):
            return False
        return False

    def reset_robot_to_pose(self, x, y, yaw):
        """Resets robot in Gazebo and re-initializes AMCL's pose estimate."""
        rospy.loginfo(f"Resetting robot to position (x={x:.2f}, y={y:.2f}, yaw={yaw:.2f})...")
        rospy.wait_for_service('/gazebo/set_model_state')
        try:
            # 1. Reset Gazebo model state directly.
            set_state_srv = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
            state_msg = ModelState(model_name='turtlebot3_waffle_pi')
            state_msg.pose.position.x, state_msg.pose.position.y = x, y
            q = tft.quaternion_from_euler(0, 0, yaw)
            state_msg.pose.orientation.x, state_msg.pose.orientation.y, state_msg.pose.orientation.z, state_msg.pose.orientation.w = q
            set_state_srv(state_msg)
            rospy.sleep(0.5)

            # 2. Publish to /initialpose to force AMCL to re-localize.
            initial_pose_msg = PoseWithCovarianceStamped()
            initial_pose_msg.header.stamp = rospy.Time.now()
            initial_pose_msg.header.frame_id = "map"
            initial_pose_msg.pose.pose = state_msg.pose
            initial_pose_msg.pose.covariance[0] = 0.25   # x variance
            initial_pose_msg.pose.covariance[7] = 0.25   # y variance
            initial_pose_msg.pose.covariance[35] = 0.068 # yaw variance
            self.initial_pose_pub.publish(initial_pose_msg)
            rospy.sleep(5.0) # Allow AMCL time to converge.

            rospy.loginfo("Robot reset complete.")
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call to set model state failed: {e}")

    def execute_action(self, action):
        """
        Executes a movement, constantly enforcing an orthogonal heading during 'forward'.
        Returns True on success, False if aborted due to an obstacle.
        """
        if self.current_pose is None: return False

        rospy.loginfo(f"Executing: '{action}'")
        twist = Twist()
        rate = rospy.Rate(50) # 50Hz control loop.

        if action == "forward":
            # Determine the ideal orthogonal heading by snapping the current yaw to the nearest 90-degree angle.
            current_yaw = self.get_yaw_from_pose(self.current_pose)
            ideal_target_yaw = round(current_yaw / (math.pi / 2)) * (math.pi / 2)

            start_time = rospy.Time.now()
            while (rospy.Time.now() - start_time).to_sec() < self.forward_duration:
                if rospy.is_shutdown(): break
                if self.check_for_obstacles():
                    self.cmd_vel_pub.publish(Twist())
                    return False

                # Use a P-controller to correct any deviation from the ideal heading.
                heading_error = normalize_angle(ideal_target_yaw - self.get_yaw_from_pose(self.current_pose))
                twist.angular.z = self.heading_kp * heading_error
                twist.linear.x = self.linear_speed
                self.cmd_vel_pub.publish(twist)
                rate.sleep()

        elif "turn" in action:
            current_yaw = self.get_yaw_from_pose(self.current_pose)
            angle = math.pi / 2 if action == "turn_left" else -math.pi / 2
            target_yaw = normalize_angle(current_yaw + angle)

            while abs(normalize_angle(target_yaw - self.get_yaw_from_pose(self.current_pose))) > self.angle_tolerance:
                if rospy.is_shutdown(): break
                if self.check_for_obstacles():
                    self.cmd_vel_pub.publish(Twist())
                    return False

                # Use a P-controller to turn towards the target angle.
                error = normalize_angle(target_yaw - self.get_yaw_from_pose(self.current_pose))
                angular_vel = self.heading_kp * error
                twist.angular.z = max(-self.angular_speed, min(self.angular_speed, angular_vel))
                self.cmd_vel_pub.publish(twist)
                rate.sleep()

        self.cmd_vel_pub.publish(Twist()) # Stop the robot.
        rospy.sleep(0.5)
        return True

    def publish_grid_visualization(self, event=None):
        """Publishes a line-list marker to draw the grid in RViz."""
        grid_marker = Marker()
        grid_marker.header.frame_id = "map"
        grid_marker.ns = "grid_lines"
        grid_marker.type = Marker.LINE_LIST
        grid_marker.action = Marker.ADD
        grid_marker.pose.orientation.w = 1.0
        grid_marker.scale.x = 0.03  # Line thickness.
        grid_marker.color = ColorRGBA(0.0, 0.8, 1.0, 0.8)  # Bright Cyan.

        for r in range(self.grid_rows + 1):
            y = self.grid_world_origin_y + r * self.cell_height
            grid_marker.points.append(Point(self.grid_world_origin_x, y, 0.01))
            grid_marker.points.append(Point(self.grid_world_origin_x + self.grid_world_width, y, 0.01))
        for c in range(self.grid_cols + 1):
            x = self.grid_world_origin_x + c * self.cell_width
            grid_marker.points.append(Point(x, self.grid_world_origin_y, 0.01))
            grid_marker.points.append(Point(x, self.grid_world_origin_y + self.grid_world_height, 0.01))
        self.grid_pub.publish(grid_marker)

    def publish_goal_marker(self):
        """Publishes a persistent marker to visualize the goal location."""
        marker = Marker()
        marker.header.frame_id = "map"
        marker.ns = "goal_location"
        marker.id = 0
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD
        marker.lifetime = rospy.Duration(0)  # Lives forever.

        marker.pose.position.x = self.goal_x
        marker.pose.position.y = self.goal_y
        marker.pose.position.z = 0.05  # Slightly above the grid.
        marker.pose.orientation.w = 1.0

        marker.scale.x = self.cell_width * 0.9   # Cylinder diameter.
        marker.scale.y = self.cell_height * 0.9  # Cylinder diameter.
        marker.scale.z = 0.1                     # Cylinder height.
        marker.color = ColorRGBA(1.0, 0.84, 0.0, 0.7)  # Gold.

        self.goal_marker_pub.publish(marker)
        rospy.loginfo(f"Published goal marker at ({self.goal_x:.2f}, {self.goal_y:.2f}).")

    def publish_action_marker(self, pose, action_type):
        """Publishes a persistent marker for an action, obstacle, or goal."""
        marker = Marker()
        marker.header.frame_id = "map"
        marker.ns = "action_history"
        marker.id = self.marker_id_counter
        marker.action = Marker.ADD
        marker.lifetime = rospy.Duration(0)
        marker.pose = pose

        if action_type == "obstacle":
            marker.type = Marker.CUBE
            marker.scale.x = marker.scale.y = marker.scale.z = 0.3
            marker.color = ColorRGBA(1.0, 0.0, 0.0, 1.0)  # Red.
        elif action_type == "goal":
            marker.type = Marker.SPHERE
            marker.scale.x = marker.scale.y = marker.scale.z = 0.4
            marker.color = ColorRGBA(0.0, 1.0, 0.0, 1.0)  # Green.
        elif action_type == "turn_left":
            marker.type = Marker.TEXT_VIEW_FACING
            marker.text = "L"
            marker.scale.z = 0.4  # Text height.
            marker.color = ColorRGBA(0.6, 0.4, 1.0, 1.0) # Purple.
        elif action_type == "turn_right":
            marker.type = Marker.TEXT_VIEW_FACING
            marker.text = "R"
            marker.scale.z = 0.4  # Text height.
            marker.color = ColorRGBA(0.6, 0.4, 1.0, 1.0) # Purple.
        else:  # Default for "forward".
            marker.type = Marker.ARROW
            marker.scale.x, marker.scale.y, marker.scale.z = 0.4, 0.07, 0.07
            marker.color = ColorRGBA(1.0, 0.5, 0.0, 1.0)  # Orange.

        self.action_markers.markers.append(marker)
        self.action_marker_pub.publish(self.action_markers)
        self.marker_id_counter += 1

    def run_test_sequence(self):
        """Main execution loop for the test sequence."""
        # Wait for ROS services and topics to become available.
        while self.current_pose is None or self.current_scan is None:
            rospy.loginfo("Waiting for initial pose and scan data...")
            rospy.sleep(1.0)
            if rospy.is_shutdown(): return

        # Set the robot to its specified starting pose.
        self.reset_robot_to_pose(self.start_x, self.start_y, self.start_yaw)

        rospy.loginfo(f"Starting command sequence: {self.command_sequence}")
        for i, command in enumerate(self.command_sequence):
            if rospy.is_shutdown(): break

            rospy.loginfo(f"--- Step {i + 1}/{len(self.command_sequence)}: {command} ---")

            # Prevent starting a move directly into an obstacle.
            if self.check_for_obstacles():
                self.publish_action_marker(self.current_pose, "obstacle")
                break

            success = self.execute_action(command)

            if not success:
                # If the action failed, publish the red cube and stop the sequence.
                self.publish_action_marker(self.current_pose, "obstacle")
                break

            # If the action succeeded, publish the corresponding marker.
            self.publish_action_marker(self.current_pose, command)

            # Check if the robot has reached the goal position by calculating distance.
            dx = self.current_pose.position.x - self.goal_x
            dy = self.current_pose.position.y - self.goal_y
            distance_to_goal = math.hypot(dx, dy) # Efficiently calculates sqrt(dx**2 + dy**2)

            if distance_to_goal < self.goal_radius:
                rospy.loginfo(f"🎉 GOAL REACHED at position ({self.current_pose.position.x:.2f}, {self.current_pose.position.y:.2f})! 🎉")
                self.publish_action_marker(self.current_pose, "goal")
                break # Stop the sequence after reaching the goal.

        rospy.loginfo("Movement test sequence finished.")


if __name__ == '__main__':
    try:
        tester = MovementTester()
        rospy.sleep(1.0) # Brief pause to allow connections to establish.
        tester.run_test_sequence()
    except rospy.ROSInterruptException:
        pass