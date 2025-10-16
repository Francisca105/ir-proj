#!/usr/bin/env python

"""
q_learning_agent.py

A ROS node that implements a Q-learning agent to train a TurtleBot3
to navigate a known map in a Gazebo simulation.

Author: Your Name
Date: October 2025

Key Features:
- Discretizes the map into a grid to define states.
- Uses a simple action space: forward, turn left, turn right, stay.
- Learns using the Q-learning algorithm from rewards and penalties.
- Automates training episodes by resetting the robot's pose in Gazebo.
- Saves and loads the learned Q-table for persistence.
- Can run in 'train' or 'run_policy' mode.

How to Run:
1.  Launch your Gazebo world with the TurtleBot3 and AMCL:
    $ roslaunch turtlebot3_gazebo turtlebot3_world.launch
    $ roslaunch turtlebot3_navigation turtlebot3_navigation.launch map_file:=/path/to/your/map.yaml

2.  Run this node for training:
    $ rosrun turtlebot3_qlearning q_learning_agent.py

3.  Run this node to test the learned policy:
    $ rosrun turtlebot3_qlearning q_learning_agent.py _mode:=run_policy
"""

import rospy
import random
import pickle
import tf.transformations as tft
from collections import defaultdict

# ROS Messages and Services
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState


class QLearningAgent:
    """The main class for the Q-learning agent."""

    def __init__(self):
        # --- ROS Initialization ---
        rospy.init_node('q_learning_agent', anonymous=True)
        rospy.on_shutdown(self.shutdown)

        # --- Hyperparameters & Configuration ---
        # State Representation
        self.grid_cols = 5
        self.grid_rows = 5
        self.goal_state = (3, 4)  # IMPORTANT: Change to the (row, col) of your Waypoint 3

        # Q-Learning Parameters
        self.actions = ["forward", "turn_left", "turn_right"]  # 'stay' is implicit
        self.alpha = 0.2  # Learning rate
        self.gamma = 0.99  # Discount factor
        self.epsilon = 1.0  # Initial exploration rate
        self.epsilon_decay = 0.999
        self.min_epsilon = 0.05

        # Robot Control
        self.action_duration = 1.5  # seconds
        self.forward_speed = 0.12  # m/s
        self.turn_speed = 0.4  # rad/s

        # Reward/Penalty System
        self.goal_reward = 100
        self.collision_penalty = -75
        self.step_penalty = -1
        self.collision_distance = 0.22  # meters

        # --- State and Data Variables ---
        self.q_table = defaultdict(lambda: {action: 0.0 for action in self.actions})
        self.map_data = None
        self.cell_width = 0
        self.cell_height = 0
        self.map_origin_x = 0
        self.map_origin_y = 0

        self.current_pose = None
        self.current_scan = None
        self.current_state = None

        # --- Publishers and Subscribers ---
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self.pose_callback)
        rospy.Subscriber('/scan', LaserScan, self.scan_callback)

        # One-time map setup
        self.setup_map()

    def setup_map(self):
        """Waits for the map topic and calculates grid cell dimensions."""
        rospy.loginfo("Waiting for map...")
        try:
            map_msg = rospy.wait_for_message('/map', OccupancyGrid, timeout=15.0)
            self.map_data = map_msg
            self.map_origin_x = self.map_data.info.origin.position.x
            self.map_origin_y = self.map_data.info.origin.position.y

            map_width_meters = self.map_data.info.width * self.map_data.info.resolution
            map_height_meters = self.map_data.info.height * self.map_data.info.resolution

            self.cell_width = map_width_meters / self.grid_cols
            self.cell_height = map_height_meters / self.grid_rows

            rospy.loginfo("Map setup complete.")
            rospy.loginfo(
                f"Grid: {self.grid_cols}x{self.grid_rows}, Cell size: {self.cell_width:.2f}m x {self.cell_height:.2f}m")

        except rospy.ROSException as e:
            rospy.logerr(f"Failed to get map: {e}")
            rospy.signal_shutdown("Could not get map.")

    def pose_callback(self, msg):
        """Updates the robot's current pose and state."""
        self.current_pose = msg.pose.pose
        if self.map_data:  # Ensure map is set up before converting
            self.current_state = self.pose_to_state(self.current_pose)

    def scan_callback(self, msg):
        """Updates the robot's current laser scan data."""
        self.current_scan = msg

    def pose_to_state(self, pose):
        """Converts a continuous pose (x, y) to a discrete grid state (row, col)."""
        x = pose.position.x
        y = pose.position.y

        col = int((x - self.map_origin_x) / self.cell_width)
        row = int((y - self.map_origin_y) / self.cell_height)

        return max(0, min(row, self.grid_rows - 1)), max(0, min(col, self.grid_cols - 1))

    def choose_action(self, state):
        """Implements the epsilon-greedy policy to choose an action."""
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            q_values = self.q_table[state]
            max_q = max(q_values.values())
            best_actions = [action for action, q in q_values.items() if q == max_q]
            return random.choice(best_actions)

    def execute_action(self, action):
        """Publishes Twist messages to perform the chosen action."""
        twist = Twist()
        if action == "forward":
            twist.linear.x = self.forward_speed
        elif action == "turn_left":
            twist.angular.z = self.turn_speed
        elif action == "turn_right":
            twist.angular.z = -self.turn_speed

        self.cmd_vel_pub.publish(twist)
        rospy.sleep(self.action_duration)
        self.cmd_vel_pub.publish(Twist())  # Stop the robot
        rospy.sleep(0.5)

    def get_reward(self, state):
        """Determines the reward based on the current state and sensor data."""
        if state == self.goal_state:
            return self.goal_reward

        if self.current_scan:
            if min(self.current_scan.ranges) < self.collision_distance:
                return self.collision_penalty

        return self.step_penalty

    def reset_simulation(self):
        """Resets the robot to a random, valid pose in the Gazebo simulation."""
        rospy.loginfo("Resetting simulation...")
        rospy.wait_for_service('/gazebo/set_model_state')
        try:
            set_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)

            # TODO: Implement a more robust random position generator
            start_x = 2
            start_y = 1
            random_yaw = 0
            quaternion = tft.quaternion_from_euler(0, 0, random_yaw)

            state_msg = ModelState()
            state_msg.model_name = 'turtlebot3_waffle_pi'  # Match your robot model
            state_msg.pose.position.x = start_x
            state_msg.pose.position.y = start_y
            state_msg.pose.orientation.x = quaternion[0]
            state_msg.pose.orientation.y = quaternion[1]
            state_msg.pose.orientation.z = quaternion[2]
            state_msg.pose.orientation.w = quaternion[3]

            set_state(state_msg)
            rospy.sleep(0.5)
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")

    def run_episode(self):
        """Runs a single training episode until a terminal state is reached."""
        # Wait until we have a valid state
        while self.current_state is None and not rospy.is_shutdown():
            rospy.sleep(0.1)

        current_state = self.current_state
        rospy.loginfo(f"Starting episode from state: {current_state}")

        done = False
        step_count = 0
        max_steps = 150  # Prevent infinitely long episodes

        while not done and not rospy.is_shutdown() and step_count < max_steps:
            action = self.choose_action(current_state)
            self.execute_action(action)

            new_state = self.current_state
            reward = self.get_reward(new_state)

            if reward == self.goal_reward or reward == self.collision_penalty:
                done = True

            old_q = self.q_table[current_state][action]
            next_max_q = max(self.q_table[new_state].values())

            new_q = old_q + self.alpha * (reward + self.gamma * next_max_q - old_q)
            self.q_table[current_state][action] = new_q

            current_state = new_state
            step_count += 1

        reason = "Max steps"
        if reward == self.goal_reward:
            reason = "Goal reached"
        elif reward == self.collision_penalty:
            reason = "Collision"
        rospy.loginfo(f"Episode finished. Reason: {reason}")
        return reason

    def save_q_table(self, filename="q_table_sim.pkl"):
        """Saves the Q-table to a file."""
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        rospy.loginfo(f"Q-table saved to {filename}")

    def load_q_table(self, filename="q_table_sim.pkl"):
        """Loads a Q-table from a file."""
        try:
            with open(filename, 'rb') as f:
                data = pickle.load(f)
                self.q_table = defaultdict(lambda: {action: 0.0 for action in self.actions}, data)
            rospy.loginfo(f"Q-table loaded from {filename}")
        except FileNotFoundError:
            rospy.logwarn("Q-table file not found. Starting with a new table.")

    def shutdown(self):
        """Stops the robot when the node is shut down."""
        rospy.loginfo("Shutting down. Stopping robot.")
        self.cmd_vel_pub.publish(Twist())
        rospy.sleep(1)


if __name__ == '__main__':
    agent = QLearningAgent()
    mode = rospy.get_param("~mode", "train")  # Default to 'train' mode

    if mode == "train":
        num_episodes = 5
        agent.load_q_table()  # Continue training if a table exists

        for episode in range(num_episodes):
            rospy.loginfo(f"--- Starting Episode {episode + 1}/{num_episodes} ---")
            agent.reset_simulation()
            agent.run_episode()

            agent.epsilon = max(agent.min_epsilon, agent.epsilon * agent.epsilon_decay)
            rospy.loginfo(f"Epsilon decayed to: {agent.epsilon:.3f}")

            if (episode + 1) % 25 == 0:
                agent.save_q_table()

        rospy.loginfo("Training finished.")
        agent.save_q_table()

    elif mode == "run_policy":
        agent.load_q_table()
        agent.epsilon = 0.0  # Pure exploitation
        rospy.loginfo("--- Running learned policy ---")

        agent.reset_simulation()  # Reset to a random start to test
        agent.run_episode()

        rospy.loginfo("Policy demonstration finished.")