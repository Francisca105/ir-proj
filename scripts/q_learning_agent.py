#!/usr/bin/env python3

"""
A ROS node to train and run a Q-learning agent for robot navigation.
It uses the grid, feedback-controlled movements, and visualization
from the original 'test_movements.py' script as its foundation.

This script is adapted to use 'argparse' for standard Python
command-line arguments.
"""

import rospy
import tf.transformations as tft
import math
import random
import pickle
import pandas as pd
import os
import argparse  # <-- ADDED
import sys  # <-- ADDED
from datetime import datetime
from collections import defaultdict

# ROS Messages and Services
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped, Pose, Point
from sensor_msgs.msg import LaserScan
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA


def normalize_angle(angle):
    """Normalize an angle to the range [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class QLearningAgent:
    """Implements a Q-learning agent using robust movement primitives."""

    def __init__(self, mode="train"):
        rospy.init_node('q_learning_agent', anonymous=True)
        rospy.on_shutdown(self.shutdown)

        self.mode = mode

        # === World and Goal Definition ===
        self.start_x = 3.5  # Default initial robot x position (meters).
        self.start_y = 0.5  # Default initial robot y position (meters).
        self.start_yaw = math.pi / 2  # Default initial robot orientation (radians).

        self.goal_x = 3.5  # Target x position for the goal (meters).
        self.goal_y = 2.5  # Target y position for the goal (meters).

        self.collision_distance = 0.20  # Abort if an obstacle is closer than this (meters).

        # === Grid and World Definition ===
        self.grid_world_origin_x = -4.0
        self.grid_world_origin_y = -0.8
        self.grid_world_width = 10.0
        self.grid_world_height = 8.0
        self.grid_cols = 10
        self.grid_rows = 8
        self.cell_width = self.grid_world_width / self.grid_cols
        self.cell_height = self.grid_world_height / self.grid_rows

        # Convert world goal to grid state
        self.goal_state = self.coords_to_state(self.goal_x, self.goal_y)
        if self.goal_state is None:
            rospy.logerr(f"Goal ({self.goal_x}, {self.goal_y}) is outside the defined grid! Shutting down.")
            rospy.signal_shutdown("Goal is off-grid.")
            return
        rospy.loginfo(f"Grid setup: {self.grid_rows}x{self.grid_cols} cells. Goal state: {self.goal_state}")

        # === Robot Control Parameters (from test_movements.py) ===
        self.linear_speed = 0.15  # Speed for moving forward (m/s).
        self.angular_speed = 0.5  # Max speed for turning (rad/s).
        self.forward_duration = self.cell_width / self.linear_speed  # Time to cross one cell
        self.heading_kp = 1.5  # Proportional gain for heading correction.
        self.angle_tolerance = 0.05  # Radian tolerance for completing a turn.

        # === Q-Learning Hyperparameters ===
        self.actions = ["forward", "turn_left", "turn_right"]  # Actions supported by execute_action
        self.alpha = 0.1  # Learning rate
        self.gamma = 0.99  # Discount factor
        self.epsilon = 0.1  # Initial exploration rate
        self.epsilon_decay = 0.999  # Decay rate per episode
        self.min_epsilon = 0.01  # Minimum exploration rate

        # === Reward/Penalty System ===
        self.goal_reward = 100
        self.collision_penalty = -75
        self.step_penalty = -0.5
        self.rotation_penalty = -20

        # === File and Data Management ===
        results_dir = 'results_qlearning'
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.q_table_path = os.path.join(results_dir, f"{timestamp}_q_table.pkl")
        self.log_path = os.path.join(results_dir, f"{timestamp}_training_log.csv")

        self.q_table = defaultdict(lambda: {action: 0.0 for action in self.actions})
        self.training_log = []
        
        # === Exploration Tracking ===
        self.visited_states = defaultdict(int)  # Count visits to each state
        self.exploration_bonus = 5.0  # Bonus reward for visiting new/rarely visited cells
        self.exploration_decay = 0.5  # Bonus decays as: bonus / (1 + visits)^decay

        # === ROS State Variables ===
        self.current_pose = None
        self.current_scan = None
        self.current_state = None  # The (row, col) of the agent
        self.action_markers = MarkerArray()
        self.marker_id_counter = 0

        # === ROS Publishers and Subscribers ===
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.grid_pub = rospy.Publisher('/q_learning/grid', Marker, queue_size=1, latch=True)
        self.goal_marker_pub = rospy.Publisher('/q_learning/goal_marker', Marker, queue_size=1, latch=True)
        self.policy_pub = rospy.Publisher('/q_learning/policy_viz', MarkerArray, queue_size=1, latch=True)
        self.action_marker_pub = rospy.Publisher('/q_learning/action_path', MarkerArray, queue_size=10)
        self.initial_pose_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=10)

        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self.pose_callback)
        rospy.Subscriber('/scan', LaserScan, self.scan_callback)

        # Publish persistent visualizations
        self.publish_grid_visualization()
        self.publish_goal_marker()

        # Timer to update policy viz
        rospy.Timer(rospy.Duration(5.0), self.publish_policy_visualization)
        rospy.loginfo("Q-Learning Agent node initialized.")

    def pose_callback(self, msg):
        self.current_pose = msg.pose.pose
        # Update the agent's discrete state on every pose update
        self.current_state = self.coords_to_state(self.current_pose.position.x, self.current_pose.position.y)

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
            return None  # Coordinates are outside the defined grid.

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
            view_angle_rad = math.radians(180)
            indices_per_side = int((view_angle_rad / 2) / angle_per_index)
            slice1 = self.current_scan.ranges[0:indices_per_side + 1]
            slice2 = self.current_scan.ranges[-indices_per_side:]
            frontal_ranges = [r for r in (slice1 + slice2) if math.isfinite(r) and r > 0]

            if frontal_ranges and min(frontal_ranges) < self.collision_distance:
                rospy.logwarn("Obstacle detected ahead!")
                return True
        except (AttributeError, IndexError, ValueError):  # Added ValueError for min() on empty list
            return False
        return False

    def reset_simulation(self, random_start=True):
        """Resets robot in Gazebo and re-initializes AMCL's pose estimate."""

        if random_start:
            rospy.loginfo("Resetting to a random valid start state...")
            while True:
                row = random.randint(0, self.grid_rows - 1)
                col = random.randint(0, self.grid_cols - 1)
                if (row, col) != self.goal_state:
                    break  # Found a valid random start
            x, y = self.state_to_coords((row, col))
            yaw = random.choice([0, math.pi / 2, math.pi, -math.pi / 2])
        else:
            rospy.loginfo("Resetting to pre-defined start state...")
            x, y, yaw = self.start_x, self.start_y, self.start_yaw

        rospy.loginfo(f"Resetting robot to (x={x:.2f}, y={y:.2f}, yaw={yaw:.2f})...")
        rospy.wait_for_service('/gazebo/set_model_state')

        try:
            # 1. Reset Gazebo model state directly.
            set_state_srv = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
            state_msg = ModelState(model_name='turtlebot3_waffle_pi')  # Adjust model name if needed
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
            initial_pose_msg.pose.covariance[0] = 0.25  # x variance
            initial_pose_msg.pose.covariance[7] = 0.25  # y variance
            initial_pose_msg.pose.covariance[35] = 0.068  # yaw variance

            # Publish a few times to ensure AMCL gets it
            for _ in range(3):
                self.initial_pose_pub.publish(initial_pose_msg)
                rospy.sleep(0.2)

            rospy.sleep(2.0)  # Allow AMCL time to converge.
            rospy.loginfo("Robot reset complete.")

            # 3. Clear action markers from the previous run
            self.action_markers = MarkerArray()
            clear_marker = Marker()
            clear_marker.header.frame_id = "map"
            clear_marker.ns = "action_history"
            clear_marker.action = Marker.DELETEALL
            self.action_markers.markers.append(clear_marker)
            self.action_marker_pub.publish(self.action_markers)
            self.action_markers = MarkerArray()  # Reset the list
            self.marker_id_counter = 0

        except rospy.ServiceException as e:
            rospy.logerr(f"Service call to set model state failed: {e}")

    def execute_action(self, action):
        """
        Executes a movement, constantly enforcing an orthogonal heading during 'forward'.
        Returns True on success, False if aborted due to an obstacle.
        """
        while self.current_pose is None and not rospy.is_shutdown():
            rospy.logwarn("Waiting for pose in execute_action...")
            rospy.sleep(0.2)

        # Check for obstacles *before* starting the action
        if self.check_for_obstacles():
            return False  # Collision detected immediately

        rospy.logdebug(f"Executing: '{action}'")
        twist = Twist()
        rate = rospy.Rate(50)  # 50Hz control loop.

        if "turn" in action:
            current_yaw = self.get_yaw_from_pose(self.current_pose)
            angle = math.pi / 2 if action == "turn_left" else -math.pi / 2
            target_yaw = normalize_angle(current_yaw + angle)

            while abs(normalize_angle(target_yaw - self.get_yaw_from_pose(self.current_pose))) > self.angle_tolerance:
                if rospy.is_shutdown(): break
                # No obstacle check during a turn-in-place, TBD

                error = normalize_angle(target_yaw - self.get_yaw_from_pose(self.current_pose))
                angular_vel = self.heading_kp * error
                twist.angular.z = max(-self.angular_speed, min(self.angular_speed, angular_vel))
                self.cmd_vel_pub.publish(twist)
                rate.sleep()

        current_yaw = self.get_yaw_from_pose(self.current_pose)
        ideal_target_yaw = round(current_yaw / (math.pi / 2)) * (math.pi / 2)

        start_time = rospy.Time.now()
        while (rospy.Time.now() - start_time).to_sec() < self.forward_duration:
            if rospy.is_shutdown(): break
            if self.check_for_obstacles():
                self.cmd_vel_pub.publish(Twist())
                return False  # Collision during action

            heading_error = normalize_angle(ideal_target_yaw - self.get_yaw_from_pose(self.current_pose))
            twist.angular.z = self.heading_kp * heading_error
            twist.linear.x = self.linear_speed
            self.cmd_vel_pub.publish(twist)
            rate.sleep()

        self.cmd_vel_pub.publish(Twist())  # Stop the robot.
        rospy.sleep(0.2)  # Short pause after action
        return True

    def choose_action(self, state):
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            # Explore: choose a random action
            return random.choice(self.actions)
        else:
            # Exploit: choose the best action from Q-table
            q_values = self.q_table[state]
            max_q = max(q_values.values())
            # In case of ties, pick one randomly
            best_actions = [action for action, q in q_values.items() if q == max_q]
            return random.choice(best_actions)

    def get_reward(self, new_state, collision_occurred, action):
        """Calculates the reward for the last action, including exploration bonus."""
        # Base rewards
        if collision_occurred:
            return self.collision_penalty
        if new_state == self.goal_state:
            return self.goal_reward
        
        # Calculate exploration bonus for the new state
        visit_count = self.visited_states[new_state]
        exploration_bonus = self.exploration_bonus / (1 + visit_count) ** self.exploration_decay
        
        # Base penalty + exploration bonus
        base_penalty = self.rotation_penalty if action in ["turn_left", "turn_right"] else self.step_penalty
        
        total_reward = base_penalty + exploration_bonus
        
        # Log exploration bonus for debugging (only occasionally to avoid spam)
        if visit_count < 3:
            rospy.logdebug(f"State {new_state}: visited {visit_count} times, bonus={exploration_bonus:.2f}")
        
        return total_reward

    def run_episode(self, max_steps=150, training=True):
        """Runs a single episode of Q-learning."""

        # Wait for a valid state
        while self.current_state is None and not rospy.is_shutdown():
            rospy.loginfo("Waiting for current state to start episode...")
            rospy.sleep(0.5)

        current_state = self.current_state
        rospy.loginfo(f"--- Starting Episode {len(self.training_log) + 1} from state: {current_state} ---")

        done, step_count, total_reward = False, 0, 0.0
        outcome = "timeout"
        
        # OPTION: Reset visited states per episode (encourages exploration every episode)
        # Comment this out to keep cumulative exploration tracking across all episodes
        # self.visited_states.clear()

        while not done and not rospy.is_shutdown() and step_count < max_steps:
            if current_state is None:
                rospy.logwarn("Robot is off-grid. Ending episode with collision penalty.")
                # Penalize and end, but don't do Q-update from invalid state
                total_reward += self.collision_penalty
                outcome = "off_grid"
                break

            # 1. Choose Action
            if training:
                action = self.choose_action(current_state)
            else:  # Running policy
                q_values = self.q_table.get(current_state, {a: 0.0 for a in self.actions})
                if not any(q_values.values()):
                    action = random.choice(self.actions)  # Policy not defined, act randomly
                else:
                    action = max(q_values, key=q_values.get)

            # 2. Take Action (Environment Step)
            state_before_action = current_state
            action_success = self.execute_action(action)

            # 3. Observe New State and Reward
            new_state = self.current_state  # Updated by pose_callback
            collision = not action_success
            
            # Track visited states for exploration bonus
            if new_state is not None:
                self.visited_states[new_state] += 1
            
            reward = self.get_reward(new_state, collision, action)  # Pass action to get different rewards
            total_reward += reward

            if new_state is None:  # Drove off-grid
                rospy.logwarn("Robot drove off-grid after action.")
                outcome = "off_grid"
                reward = self.collision_penalty  # Give penalty
                done = True  # End episode
                # We can still update Q for state_before_action
            elif new_state == self.goal_state:
                rospy.loginfo("🎉 GOAL REACHED! 🎉")
                outcome = "goal"
                done = True
            elif collision:
                rospy.logwarn("💥 COLLISION! 💥")
                outcome = "collision"
                done = True

            # 4. Q-Table Update (only if training)
            if training:
                old_q = self.q_table[state_before_action][action]

                # Estimate future value. If done, future value is 0.
                next_max_q = 0.0
                if not done and new_state is not None:
                    next_max_q = max(self.q_table[new_state].values())

                new_q = old_q + self.alpha * (reward + self.gamma * next_max_q - old_q)
                self.q_table[state_before_action][action] = new_q

            # 5. Visualize path (only if running policy)
            if not training and self.current_pose:
                marker_type = "obstacle" if collision else ("goal" if outcome == "goal" else action)
                self.publish_action_marker(self.current_pose, marker_type)

            current_state = new_state
            step_count += 1
            rospy.logdebug(f"Step {step_count}: S={state_before_action}, A={action}, R={reward}, S'={new_state}")

        rospy.loginfo(
            f"--- Episode Finished. Reason: {outcome}, Steps: {step_count}, Total Reward: {total_reward:.2f} ---")

        # Log episode data
        if training:
            self.training_log.append({
                'episode': len(self.training_log) + 1,
                'outcome': outcome,
                'steps': step_count,
                'total_reward': total_reward,
                'epsilon': self.epsilon
            })

        # Decay epsilon after a training episode
        if training:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        return outcome

    # === Visualization Methods ===

    def publish_grid_visualization(self, event=None):
        """Publishes a line-list marker to draw the grid in RViz."""
        grid_marker = Marker()
        grid_marker.header.frame_id = "map"
        grid_marker.ns = "grid_lines"
        grid_marker.type = Marker.LINE_LIST
        grid_marker.action = Marker.ADD
        grid_marker.pose.orientation.w = 1.0
        grid_marker.scale.x = 0.02  # Line thickness.
        grid_marker.color = ColorRGBA(0.0, 0.8, 1.0, 0.5)  # Bright Cyan
        grid_marker.lifetime = rospy.Duration(0)  # Persistent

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
        marker.pose.position.x, marker.pose.position.y = self.state_to_coords(self.goal_state)
        marker.pose.position.z = 0.05
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.cell_width * 0.9
        marker.scale.y = self.cell_height * 0.9
        marker.scale.z = 0.1
        marker.color = ColorRGBA(1.0, 0.84, 0.0, 0.7)  # Gold.
        self.goal_marker_pub.publish(marker)

    def publish_action_marker(self, pose, action_type):
        """Publishes a marker for a single step in a policy run."""
        marker = Marker()
        marker.header.frame_id = "map"
        marker.ns = "action_history"
        marker.id = self.marker_id_counter
        marker.action = Marker.ADD
        marker.lifetime = rospy.Duration(0)  # Persistent for the run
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
            marker.scale.z = 0.3
            marker.color = ColorRGBA(0.6, 0.4, 1.0, 1.0)  # Purple.
        elif action_type == "turn_right":
            marker.type = Marker.TEXT_VIEW_FACING
            marker.text = "R"
            marker.scale.z = 0.3
            marker.color = ColorRGBA(0.6, 0.4, 1.0, 1.0)  # Purple.
        else:  # "forward"
            marker.type = Marker.ARROW
            marker.scale.x, marker.scale.y, marker.scale.z = 0.4, 0.07, 0.07
            marker.color = ColorRGBA(1.0, 0.5, 0.0, 1.0)  # Orange.

        self.action_markers.markers.append(marker)
        self.action_marker_pub.publish(self.action_markers)
        self.marker_id_counter += 1

    def publish_policy_visualization(self, event=None):
        """Publishes a MarkerArray showing the best action for each state."""
        policy_markers = MarkerArray()
        marker_id = 0

        # Delete old markers first
        clear_marker = Marker()
        clear_marker.header.frame_id = "map"
        clear_marker.ns = "q_policy"
        clear_marker.action = Marker.DELETEALL
        policy_markers.markers.append(clear_marker)

        for state, actions in self.q_table.items():
            if not any(q != 0 for q in actions.values()): continue  # Skip empty states

            best_action = max(actions, key=actions.get)
            x, y = self.state_to_coords(state)

            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = rospy.Time.now()
            marker.ns = "q_policy"
            marker.id = marker_id
            marker.action = Marker.ADD
            marker.lifetime = rospy.Duration(5.5)  # Live until next timer call
            marker.pose.position.x = x
            marker.pose.position.y = y
            marker.pose.position.z = 0.1  # Slightly above grid

            marker.type = Marker.ARROW
            marker.scale.x = self.cell_width * 0.7  # Arrow length
            marker.scale.y = self.cell_width * 0.1  # Arrow width
            marker.scale.z = self.cell_width * 0.1  # Arrow height

            # Color based on Q-value (simple mapping)
            max_q = actions[best_action]
            if max_q > 0:
                marker.color = ColorRGBA(0.0, 1.0, 0.0, 0.7)  # Green
            elif max_q < 0:
                marker.color = ColorRGBA(1.0, 0.0, 0.0, 0.7)  # Red
            else:
                marker.color = ColorRGBA(0.5, 0.5, 0.5, 0.7)  # Gray

            # Orient arrow based on action
            if best_action == "forward":
                # This viz is imperfect as it doesn't account for robot orientation.
                # For now, let's just show 'forward' as 'up' on the grid (+Y).
                q = tft.quaternion_from_euler(0, 0, math.pi / 2)
            elif best_action == "turn_left":
                q = tft.quaternion_from_euler(0, 0, math.pi)  # Point left
            elif best_action == "turn_right":
                q = tft.quaternion_from_euler(0, 0, 0)  # Point right

            marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z, marker.pose.orientation.w = q
            policy_markers.markers.append(marker)
            marker_id += 1

        self.policy_pub.publish(policy_markers)

    # === Data and Shutdown Methods ===

    def save_q_table(self):
        """Saves the Q-table to a pickle file."""
        with open(self.q_table_path, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        rospy.loginfo(f"Q-table saved to {self.q_table_path}")

    def load_q_table(self, file_path):
        """Loads a Q-table from a pickle file."""
        try:
            with open(file_path, 'rb') as f:
                self.q_table = defaultdict(lambda: {a: 0.0 for a in self.actions}, pickle.load(f))
            rospy.loginfo(f"Q-table loaded from {file_path}")
            return True
        except FileNotFoundError:
            rospy.logerr(f"Q-table file not found at {file_path}. Cannot run policy.")
            return False
        except Exception as e:
            rospy.logerr(f"Failed to load Q-table: {e}")
            return False

    def save_log(self):
        """Saves the episode training log to a CSV file."""
        if not self.training_log:
            return
        pd.DataFrame(self.training_log).to_csv(self.log_path, index=False)
        rospy.loginfo(f"Training log saved to {self.log_path}")

    # --- MODIFIED: Use self.mode instead of rospy.get_param ---
    def shutdown(self):
        """Called on ROS shutdown."""
        rospy.loginfo("Shutting down... Stopping robot and saving data.")
        self.cmd_vel_pub.publish(Twist())  # Stop the robot

        # Save data if in training mode
        if self.mode == "train":
            self.save_log()
            self.save_q_table()

        rospy.sleep(1)


if __name__ == '__main__':
    # 1. Set up the argument parser
    parser = argparse.ArgumentParser(description="ROS Q-Learning Agent for Robot Navigation")
    subparsers = parser.add_subparsers(dest='mode', required=True,
                                       help="Select mode: 'train' or 'run_policy'")

    # Sub-parser for 'train' mode
    train_parser = subparsers.add_parser('train', help='Train a new Q-learning agent.')
    train_parser.add_argument('-e', '--episodes', type=int, default=100,
                              help='Number of episodes to train for. Default: 100')
    train_parser.add_argument('-l', '--load_file', type=str,
                              help='(Optional) Path to a .pkl Q-table to load and continue training.')

    # Sub-parser for 'run_policy' mode
    run_parser = subparsers.add_parser('run_policy', help='Run the learned policy from a Q-table file.')
    run_parser.add_argument('q_table_file', type=str,
                            help='Path to the .pkl Q-table file to run.')

    # 2. Parse arguments, filtering out ROS-specific ones
    # We pass rospy.myargv()[1:] to argparse to strip ROS args (like __name, __log, etc.)
    # This allows you to still use ROS remappings!
    args = parser.parse_args(rospy.myargv(argv=sys.argv)[1:])

    agent = None  # Initialize agent to None for the 'finally' block
    try:
        # 3. Initialize the agent, passing the mode
        agent = QLearningAgent(mode=args.mode)

        # Wait for ROS to be fully ready
        while agent.current_pose is None or agent.current_scan is None:
            rospy.loginfo("Waiting for initial pose and scan data...")
            rospy.sleep(1.0)
            if rospy.is_shutdown():
                raise rospy.ROSInterruptException("Shutdown while waiting for data.")

        # 4. Execute the chosen mode
        if args.mode == "train":
            num_episodes = args.episodes
            rospy.loginfo(f"--- Starting Training for {num_episodes} episodes ---")

            # (Optional) Load existing Q-table if one was provided
            if args.load_file:
                rospy.loginfo(f"Attempting to load Q-table from {args.load_file}...")
                if not agent.load_q_table(args.load_file):
                    rospy.logwarn("Could not load Q-table. Starting from scratch.")
                else:
                    rospy.loginfo("Successfully loaded Q-table to continue training.")

            # Main training loop
            for episode in range(num_episodes):
                if rospy.is_shutdown(): break
                rospy.loginfo(f"--- Starting Episode {episode + 1}/{num_episodes} ---")
                agent.reset_simulation(random_start=False)
                agent.run_episode(max_steps=150, training=True)
                rospy.loginfo(f"Epsilon decayed to: {agent.epsilon:.3f}")

                # Periodically save
                if (episode + 1) % 25 == 0:
                    agent.save_q_table()
                    agent.save_log()

            rospy.loginfo("--- Training finished. ---")

        elif args.mode == "run_policy":
            q_table_file = args.q_table_file
            if agent.load_q_table(q_table_file):
                rospy.loginfo("--- Running learned policy (Epsilon=0) ---")
                agent.reset_simulation(random_start=False)  # Start from defined pose
                agent.run_episode(max_steps=150, training=False)
                rospy.loginfo("--- Policy demonstration finished. ---")
            else:
                rospy.logerr(f"Failed to run policy because Q-table could not be loaded from {q_table_file}")

    except rospy.ROSInterruptException:
        rospy.loginfo("Q-learning node interrupted.")
    except Exception as e:
        rospy.logerr(f"An unhandled exception occurred: {e}")
    finally:
        # Ensure robot is stopped even if __main__ fails
        if agent and agent.cmd_vel_pub:
            # If agent initialized, use its publisher
            agent.cmd_vel_pub.publish(Twist())
        else:
            # Fallback publisher if agent failed to initialize
            rospy.Publisher('/cmd_vel', Twist, queue_size=1).publish(Twist())