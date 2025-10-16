#!/usr/bin/env python3


"""
mudei a versao de python para 3, se n tiveres a 3 muda de volta ig xD

q_learning_agent_final.py

A ROS node implementing a robust Q-learning agent for a TurtleBot3 in Gazebo.
This version includes real-time RViz visualizations, feedback-controlled actions,
and saves all results to a timestamped folder.

Author: Your Name
Date: October 2025
"""

import rospy
import random
import pickle
import pandas as pd
import tf.transformations as tft
import math
import os
from datetime import datetime
from collections import defaultdict

# ROS Messages and Services
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped, Pose, Point
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA


def normalize_angle(angle):
    """Normalize an angle to the range [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class QLearningAgent:
    """The main class for the Q-learning agent with feedback control and RViz viz."""

    def __init__(self):
        rospy.init_node('q_learning_agent', anonymous=True)
        rospy.on_shutdown(self.shutdown)

        self.grid_world_origin_x = -4.0  # The X coordinate of the grid's bottom-left corner
        self.grid_world_origin_y = -1.0  # The Y coordinate of the grid's bottom-left corner
        self.grid_world_width = 10.0  # The total width of the grid in meters
        self.grid_world_height = 20.0  # The total height of the grid in meters

        # --- Hyperparameters & Configuration ---
        self.grid_cols = 10
        self.grid_rows = 20
        self.goal_state = (3, 0)

        # Q-Learning Parameters
        self.actions = ["forward", "turn_left", "turn_right", "stay"]
        self.alpha = 0.2
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_decay = 0.999
        self.min_epsilon = 0.05

        # Robot Control (Feedback Controller)
        self.max_linear_speed = 0.15
        self.max_angular_speed = 0.5
        self.kp_angular = 1.5
        self.kp_linear = 0.5
        self.distance_tolerance = 0.05
        self.angle_tolerance = 0.1

        # Reward/Penalty System
        self.goal_reward = 100
        self.collision_penalty = -75
        self.step_penalty = -1
        self.collision_distance = 0.10

        # --- File and Data Management ---
        results_dir = 'results_qlearning'
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.q_table_path = os.path.join(results_dir, f"{timestamp}_q_table.pkl")
        self.log_path = os.path.join(results_dir, f"{timestamp}_training_log.csv")

        self.q_table = defaultdict(lambda: {action: 0.0 for action in self.actions})
        self.training_log = []
        self.q_value_log_state_action = ((1, 1), 'forward')

        self.map_data = None
        self.cell_width = self.grid_world_width / self.grid_cols
        self.cell_height = self.grid_world_height / self.grid_rows
        rospy.loginfo(
            f"Grid setup: {self.grid_rows}x{self.grid_cols} grid over a {self.grid_world_width}x{self.grid_world_height}m area.")
        rospy.loginfo(f"Calculated cell size: {self.cell_width:.2f}m x {self.cell_height:.2f}m")

        self.current_pose, self.current_scan, self.current_state = None, None, None

        # --- Publishers and Subscribers ---
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.grid_pub = rospy.Publisher('/q_learning/grid', Marker, queue_size=1, latch=True)
        self.policy_pub = rospy.Publisher('/q_learning/policy', MarkerArray, queue_size=1)

        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self.pose_callback)
        rospy.Subscriber('/scan', LaserScan, self.scan_callback)

        self.setup_map()

        rospy.Timer(rospy.Duration(1.0), self.publish_visualizations)

    def setup_map(self):
        rospy.loginfo("Waiting for map...")
        try:
            # We just wait for the message to ensure the map server is up.
            self.map_data = rospy.wait_for_message('/map', OccupancyGrid, timeout=15.0)
            rospy.loginfo("Map is available.")
        except rospy.ROSException as e:
            rospy.logerr(f"Failed to get map: {e}")
            rospy.signal_shutdown("Could not get map.")

    def pose_callback(self, msg):
        self.current_pose = msg.pose.pose
        if self.map_data:
            self.current_state = self.pose_to_state(self.current_pose)

    def scan_callback(self, msg):
        self.current_scan = msg

    def pose_to_state(self, pose):
        x, y = pose.position.x, pose.position.y
        # Calculate column and row relative to the grid's origin
        col = int((x - self.grid_world_origin_x) / self.cell_width)
        row = int((y - self.grid_world_origin_y) / self.cell_height)

        # Clamp the values to be within the grid boundaries
        row = max(0, min(row, self.grid_rows - 1))
        col = max(0, min(col, self.grid_cols - 1))
        return (row, col)

    def state_to_coords(self, state):
        row, col = state
        # Calculate world coordinates from the grid state and the grid's origin
        x = self.grid_world_origin_x + (col + 0.5) * self.cell_width
        y = self.grid_world_origin_y + (row + 0.5) * self.cell_height
        return x, y

    def get_yaw_from_pose(self, pose):
        orientation_q = pose.orientation
        _, _, yaw = tft.euler_from_quaternion([orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w])
        return yaw

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            q_values = self.q_table[state]
            max_q = max(q_values.values())
            best_actions = [action for action, q in q_values.items() if q == max_q]
            return random.choice(best_actions)

    def get_reward(self, state):
        if state == self.goal_state: return self.goal_reward
        if self.current_scan and min(self.current_scan.ranges) < self.collision_distance: return self.collision_penalty
        return self.step_penalty

    def execute_action(self, action):
        if self.current_pose is None: return

        if action == "stay":
            rospy.sleep(1.0)
            return

        current_yaw = self.get_yaw_from_pose(self.current_pose)
        twist = Twist()
        rate = rospy.Rate(10)

        if "turn" in action:
            angle = math.pi / 2 if action == "turn_left" else -math.pi / 2
            target_yaw = normalize_angle(current_yaw + angle)

            while abs(normalize_angle(target_yaw - self.get_yaw_from_pose(
                    self.current_pose))) > self.angle_tolerance and not rospy.is_shutdown():
                current_yaw = self.get_yaw_from_pose(self.current_pose)
                error = normalize_angle(target_yaw - current_yaw)
                twist.angular.z = max(-self.max_angular_speed, min(self.max_angular_speed, self.kp_angular * error))
                self.cmd_vel_pub.publish(twist)
                rate.sleep()

        elif action == "forward":
            current_row, current_col = self.current_state
            if abs(current_yaw) < math.pi / 4:
                target_state = (current_row, current_col + 1)
            elif abs(current_yaw - math.pi / 2) < math.pi / 4:
                target_state = (current_row + 1, current_col)
            elif abs(current_yaw) > 3 * math.pi / 4:
                target_state = (current_row, current_col - 1)
            else:
                target_state = (current_row - 1, current_col)
            target_x, target_y = self.state_to_coords(target_state)

            while not rospy.is_shutdown():
                current_x, current_y = self.current_pose.position.x, self.current_pose.position.y
                current_yaw = self.get_yaw_from_pose(self.current_pose)

                distance_error = math.sqrt((target_x - current_x) ** 2 + (target_y - current_y) ** 2)
                if distance_error < self.distance_tolerance: break

                angle_to_target = math.atan2(target_y - current_y, target_x - current_x)
                angle_error = normalize_angle(angle_to_target - current_yaw)

                twist.linear.x = max(0, min(self.max_linear_speed, self.kp_linear * distance_error))
                twist.angular.z = max(-self.max_angular_speed,
                                      min(self.max_angular_speed, self.kp_angular * angle_error))
                self.cmd_vel_pub.publish(twist)
                rate.sleep()

        self.cmd_vel_pub.publish(Twist())
        rospy.sleep(0.5)

    def run_episode(self):
        while self.current_state is None and not rospy.is_shutdown(): rospy.sleep(0.1)
        current_state = self.current_state
        rospy.loginfo(f"Starting episode from state: {current_state}")

        done, step_count, max_steps, outcome = False, 0, 150, "timeout"
        while not done and not rospy.is_shutdown() and step_count < max_steps:
            action = self.choose_action(current_state)
            self.execute_action(action)
            new_state = self.current_state
            reward = self.get_reward(new_state)

            if reward == self.goal_reward:
                done, outcome = True, "goal"
            elif reward == self.collision_penalty:
                done, outcome = True, "collision"

            old_q = self.q_table[current_state][action]
            next_max_q = max(self.q_table[new_state].values())
            new_q = old_q + self.alpha * (reward + self.gamma * next_max_q - old_q)
            self.q_table[current_state][action] = new_q
            current_state, step_count = new_state, step_count + 1

        rospy.loginfo(f"Episode finished. Reason: {outcome}")
        tracked_q_value = self.q_table.get(self.q_value_log_state_action[0], {}).get(self.q_value_log_state_action[1],
                                                                                     0)
        self.training_log.append({'outcome': outcome, 'q_value': tracked_q_value})
        return outcome

    def reset_simulation(self):
        rospy.loginfo("Resetting simulation and AMCL pose...")
        rospy.wait_for_service('/gazebo/set_model_state')
        initial_pose_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=10)
        try:
            start_x, start_y = 0.5, 0.5
            random_yaw = 0
            # random_yaw = random.uniform(-math.pi, math.pi)
            quaternion = tft.quaternion_from_euler(0, 0, random_yaw)
            set_state_srv = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
            state_msg = ModelState(model_name='turtlebot3_waffle_pi')
            state_msg.pose.position.x, state_msg.pose.position.y = start_x, start_y
            state_msg.pose.orientation.x, state_msg.pose.orientation.y, state_msg.pose.orientation.z, state_msg.pose.orientation.w = quaternion
            set_state_srv(state_msg)
            initial_pose_msg = PoseWithCovarianceStamped()
            initial_pose_msg.header.stamp, initial_pose_msg.header.frame_id = rospy.Time.now(), "map"
            initial_pose_msg.pose.pose = state_msg.pose
            initial_pose_msg.pose.covariance[0], initial_pose_msg.pose.covariance[7], initial_pose_msg.pose.covariance[
                35] = 0.25, 0.25, 0.06
            rospy.sleep(1.0);
            initial_pose_pub.publish(initial_pose_msg)
            rospy.loginfo("AMCL pose re-initialized.")
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")

    def publish_visualizations(self, event=None):
        if not self.map_data: return

        grid_marker = Marker()
        grid_marker.header.frame_id = "map"
        grid_marker.header.stamp = rospy.Time.now()
        grid_marker.ns = "q_grid"
        grid_marker.id = 0
        grid_marker.type = Marker.CUBE_LIST
        grid_marker.action = Marker.ADD
        grid_marker.pose.orientation.w = 1.0
        grid_marker.scale.x, grid_marker.scale.y, grid_marker.scale.z = self.cell_width, self.cell_height, 0.01
        grid_marker.color = ColorRGBA(0.0, 1.0, 0.0, 0.2)

        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                x, y = self.state_to_coords((r, c))
                grid_marker.points.append(Point(x=x, y=y, z=0.0))
        self.grid_pub.publish(grid_marker)

        policy_markers = MarkerArray()
        marker_id = 0
        for state, actions in self.q_table.items():
            if not any(q != 0 for q in actions.values()): continue

            best_action = max(actions, key=actions.get)
            marker = Marker()
            marker.header.frame_id, marker.header.stamp = "map", rospy.Time.now()
            marker.ns, marker.id, marker.action = "q_policy", marker_id, Marker.ADD
            marker.lifetime = rospy.Duration(1.1)
            x, y = self.state_to_coords(state)
            marker.pose.position.x, marker.pose.position.y = x, y

            if best_action == "stay":
                marker.type = Marker.SPHERE
                marker.scale.x, marker.scale.y, marker.scale.z = 0.2, 0.2, 0.2
                marker.color = ColorRGBA(1.0, 0.0, 0.0, 0.8)
                marker.pose.orientation.w = 1.0
            else:
                marker.type = Marker.ARROW
                marker.scale.x, marker.scale.y, marker.scale.z = 0.2, 0.05, 0.05
                marker.color = ColorRGBA(0.0, 0.0, 1.0, 0.8)
                yaw = 0
                if best_action == "forward":
                    yaw = math.pi / 2
                elif best_action == "turn_right":
                    yaw = 0
                elif best_action == "turn_left":
                    yaw = math.pi
                q = tft.quaternion_from_euler(0, 0, yaw)
                marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z, marker.pose.orientation.w = q

            policy_markers.markers.append(marker)
            marker_id += 1

        self.policy_pub.publish(policy_markers)

    def save_q_table(self):
        with open(self.q_table_path, 'wb') as f: pickle.dump(dict(self.q_table), f)
        rospy.loginfo(f"Q-table saved to {self.q_table_path}")

    def load_q_table(self, file_path):
        try:
            with open(file_path, 'rb') as f:
                self.q_table = defaultdict(lambda: {a: 0.0 for a in self.actions}, pickle.load(f))
            rospy.loginfo(f"Q-table loaded from {file_path}")
        except FileNotFoundError:
            rospy.logerr(f"Q-table file not found at {file_path}. Cannot run policy.")
            return False
        return True

    def save_log(self):
        pd.DataFrame(self.training_log).to_csv(self.log_path, index_label="episode")
        rospy.loginfo(f"Training log saved to {self.log_path}")

    def shutdown(self):
        rospy.loginfo("Shutting down. Stopping robot and saving data.")
        self.cmd_vel_pub.publish(Twist())
        self.save_log()
        self.save_q_table()
        rospy.sleep(1)


if __name__ == '__main__':
    agent = QLearningAgent()
    mode = rospy.get_param("~mode", "train")

    if mode == "train":
        num_episodes = 500
        for episode in range(num_episodes):
            rospy.loginfo(f"--- Starting Episode {episode + 1}/{num_episodes} ---")
            agent.reset_simulation()
            agent.run_episode()
            agent.epsilon = max(agent.min_epsilon, agent.epsilon * agent.epsilon_decay)
            rospy.loginfo(f"Epsilon decayed to: {agent.epsilon:.3f}")
            if (episode + 1) % 50 == 0:
                agent.save_q_table()
                agent.save_log()
        rospy.loginfo("Training finished.")

    elif mode == "run_policy":
        q_table_file = rospy.get_param("~q_table_file", "")
        if not q_table_file:
            rospy.logerr("No Q-table file specified. Use _q_table_file:=/path/to/file.pkl")
        elif agent.load_q_table(q_table_file):
            agent.epsilon = 0.0
            rospy.loginfo("--- Running learned policy ---")
            agent.reset_simulation()
            agent.run_episode()
            rospy.loginfo("Policy demonstration finished.")