#!/usr/bin/env python3

"""
A ROS node to train and run a Q-learning agent for robot navigation.

This version uses absolute actions (North, South, East, West) to
create a Markovian state representation (row, col) and abstracts
the turning/moving logic into the execute_action function.
"""

import rospy
import tf.transformations as tft
import math
import random
import pickle
import pandas as pd
import os
import argparse
import sys
from datetime import datetime
from collections import defaultdict

# ROS Messages and Services
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped, Pose, Point
from sensor_msgs.msg import LaserScan
from gazebo_msgs.srv import SetModelState
from gazebo_msgs.msg import ModelState
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA, Bool


def normalize_angle(angle):
    """Normalize an angle to the range [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class QLearningAgent:
    """Implements a Q-learning agent using robust, absolute movement primitives."""

    def __init__(self, mode="train"):
        rospy.init_node('q_learning_agent', anonymous=True)
        rospy.on_shutdown(self.shutdown)

        self.mode = mode

        # === World and Goal Definition ===
        self.respawn_points = [
            # Bottom row (y=0.5) - face North toward center
            (3.5, 0.5, math.pi / 2),  # Right edge, face North
            (-1.5, 0.5, math.pi / 2),      # Left edge, face North
            (-0.5, 0.5, math.pi / 2),      # Face North
            (0.5, 0.5, math.pi / 2),       # Face North
            (1.5, 0.5, math.pi / 2),       # Face North
            (2.5, 0.5, math.pi / 2),       # Face North


            # Row y=1.5
            (-1.5, 1.5, 0.0),              # Left edge, face East toward center
            #(-0.5, 1.5, math.pi / 2),
            #(0.5, 1.5, math.pi / 2),
            (1.5, 1.5, math.pi / 2),       # Face North
            (2.5, 1.5, math.pi / 2),       # Face North
            (3.5, 1.5, math.pi),           # Right edge, face West toward center

            # Row y=2.5 (goal row)
            (-1.5, 2.5, 0.0),              # Left edge, face East toward center
            #(-0.5, 2.5, math.pi / 2),
            #(0.5, 2.5, math.pi / 2),
            (1.5, 2.5, 0.0),               # Face East toward goal
            #(2.5, 2.5, math.pi / 2),
            #(3.5, 2.5, math.pi / 2),

            # Row y=3.5
            (-1.5, 3.5, 0.0),              # Left edge, face East toward center
            #(-0.5, 3.5, math.pi / 2),
            #(0.5, 3.5, math.pi / 2),
            (1.5, 3.5, -math.pi / 2),      # Face South
            #(2.5, 3.5, math.pi / 2),
            (3.5, 3.5, math.pi),           # Right edge, face West toward center

            # Row y=4.5
            (-1.5, 4.5, 0.0),              # Left edge, face East toward center
            #(-0.5, 4.5, math.pi / 2),
            #(0.5, 4.5, math.pi / 2),
            (1.5, 4.5, -math.pi / 2),      # Face South
            #(2.5, 4.5, math.pi / 2),
            #(3.5, 4.5, math.pi / 2),

            # Top row (y=5.5) - face South toward center
            (-1.5, 5.5, -math.pi / 2),     # Left edge, face South
            (-0.5, 5.5, -math.pi / 2),     # Face South
            (0.5, 5.5, -math.pi / 2),      # Face South
            (1.5, 5.5, -math.pi / 2),      # Face South
            (2.5, 5.5, -math.pi / 2),      # Face South
            #(3.5, 5.5, math.pi / 2),
        ]
        self.goal_x = 3.5
        self.goal_y = 2.5
        self.collision_distance = 0.15  # Reduced from 0.20 to avoid false positives
        
        #NOTE: DISABLED - Not being used.
        # === Lost Robot Detection (via AMCL covariance) ===
        self.lost_covariance_threshold = 999.0  # DISABLED - set to high value
        self.lost_time_threshold = 999.0  # DISABLED
        self.high_covariance_start_time = None  # Track when high covariance started
        self.current_covariance = None  # Store latest AMCL covariance

        # === Stuck Detection (robot not moving) ===
        self.stuck_distance_threshold = 0.1  # Minimum movement in 3 seconds
        self.stuck_time_threshold = 4.0  # Seconds before declaring stuck
        self.last_position_check_time = None  # Last time we checked position
        self.last_position = None  # Last position (x, y) for stuck detection

        self.grid_x_offset = -0.1  # Offset for grid alignment
        self.grid_y_offset = 0.1  # Offset for grid alignment

        # === Grid and World Definition ===
        self.grid_world_origin_x = -4.0 + self.grid_x_offset
        self.grid_world_origin_y = -1 + self.grid_y_offset
        self.grid_world_width = 10.0
        self.grid_world_height = 8.0
        self.grid_cols = 10
        self.grid_rows = 8
        self.cell_width = self.grid_world_width / self.grid_cols
        self.cell_height = self.grid_world_height / self.grid_rows

        self.goal_state = self.coords_to_state(self.goal_x, self.goal_y)
        if self.goal_state is None:
            rospy.logerr(f"Goal ({self.goal_x}, {self.goal_y}) is outside the defined grid! Shutting down.")
            rospy.signal_shutdown("Goal is off-grid.")
            return
        rospy.loginfo(f"Grid setup: {self.grid_rows}x{self.grid_cols} cells. Goal state: {self.goal_state}")

        # === Robot Control Parameters ===
        self.linear_speed = 0.15
        self.angular_speed = 0.5
        self.forward_duration = self.cell_width / self.linear_speed
        self.heading_kp = 1.5
        self.angle_tolerance = 0.05

        # === Q-Learning Hyperparameters ===
        self.actions = ["north", "south", "east", "west"]
        self.action_to_yaw = {
            "north": math.pi / 2,
            "south": -math.pi / 2,
            "east": 0.0,
            "west": math.pi
        }
        # *** ADDED: Opposite action mapping for penalty ***
        self.opposite_action = {
            "north": "south",
            "south": "north",
            "east": "west",
            "west": "east"
        }
        self.alpha = 0.5
        self.gamma = 0.99
        self.epsilon = 0.1
        self.epsilon_decay = 0.999
        self.min_epsilon = 0.01

        # === Reward/Penalty System ===
        self.goal_reward = 100
        self.collision_penalty = -75
        self.step_penalty = -1.0
        self.turn_penalty = -5.0
        # *** ADDED: Penalty for reversing direction ***
        self.reverse_penalty = -10.0

        # === File and Data Management ===
        results_dir = 'results_qlearning'
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = os.path.join(results_dir, timestamp)
        if not os.path.exists(self.run_dir):
            os.makedirs(self.run_dir)
            rospy.loginfo(f"Created run directory: {self.run_dir}")

        self.log_path = os.path.join(self.run_dir, "training_log.csv")
        self.q_table = defaultdict(lambda: {action: 0.0 for action in self.actions})
        self.training_log = []

        # === REMOVED: Exploration Tracking ===
        # self.visited_states = defaultdict(int)
        # self.exploration_bonus = 5.0
        # self.exploration_decay = 0.5

        # === ROS State Variables ===
        self.current_pose = None
        self.current_scan = None
        self.current_state = None
        self.qr_goal_detected = False

        # === ROS Publishers and Subscribers ===
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.grid_pub = rospy.Publisher('/q_learning/grid', Marker, queue_size=1, latch=True)
        self.goal_marker_pub = rospy.Publisher('/q_learning/goal_marker', Marker, queue_size=1, latch=True)
        self.policy_pub = rospy.Publisher('/q_learning/policy_viz', MarkerArray, queue_size=1, latch=True)
        self.initial_pose_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=10)
        self.covariance_text_pub = rospy.Publisher('/q_learning/covariance_text', Marker, queue_size=10)

        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self.pose_callback)
        rospy.Subscriber('/scan', LaserScan, self.scan_callback)
        rospy.Subscriber('/qr_goal_detected', Bool, self.qr_callback, queue_size=1)

        self.publish_grid_visualization()
        self.publish_goal_marker()

        rospy.Timer(rospy.Duration(5.0), self.publish_policy_visualization)
        rospy.loginfo("Q-Learning Agent node initialized.")

    def pose_callback(self, msg):
        self.current_pose = msg.pose.pose
        self.current_state = self.coords_to_state(self.current_pose.position.x, self.current_pose.position.y)
        
        # Extract position covariance (x, y, yaw uncertainty)
        # Covariance matrix format: [x, xy, xz, xroll, xpitch, xyaw, ...]
        # Diagonal elements: x=0, y=7, z=14, roll=21, pitch=28, yaw=35
        cov_x = msg.pose.covariance[0]
        cov_y = msg.pose.covariance[7]
        cov_yaw = msg.pose.covariance[35]
        
        # Store as tuple for visualization
        self.current_covariance = (cov_x, cov_y, cov_yaw)
        
        # Publish covariance text marker in RViz
        self.publish_covariance_marker()

    def scan_callback(self, msg):
        self.current_scan = msg

    def qr_callback(self, msg):
        # If the detector ever sends 'True', lock it in.
        # The flag will be reset by the 'run_episode' function
        # at the start of the next episode.
        if msg.data == True:
            self.qr_goal_detected = True

    def state_to_coords(self, state):
        row, col = state
        x = self.grid_world_origin_x + (col + 0.5) * self.cell_width
        y = self.grid_world_origin_y + (row + 0.5) * self.cell_height
        return x, y

    def coords_to_state(self, x, y):
        if not (self.grid_world_origin_x <= x < self.grid_world_origin_x + self.grid_world_width and
                self.grid_world_origin_y <= y < self.grid_world_origin_y + self.grid_world_height):
            return None
        col = int((x - self.grid_world_origin_x) / self.cell_width)
        row = int((y - self.grid_world_origin_y) / self.cell_height)
        return row, col

    def get_yaw_from_pose(self, pose):
        q = pose.orientation
        return tft.euler_from_quaternion([q.x, q.y, q.z, q.w])[2]

    def check_for_obstacles(self):
        """Checks for obstacles within a 30-degree cone in front of the robot."""
        if self.current_scan is None:
            return False
        try:
            angle_per_index = self.current_scan.angle_increment
            if angle_per_index == 0: return False
            view_angle_rad = math.radians(30)
            indices_per_side = int((view_angle_rad / 2) / angle_per_index)
            slice1 = self.current_scan.ranges[0:indices_per_side + 1]
            slice2 = self.current_scan.ranges[-indices_per_side:]
            frontal_ranges = [r for r in (slice1 + slice2) if math.isfinite(r) and r > 0]

            if frontal_ranges and min(frontal_ranges) < self.collision_distance:
                rospy.logwarn("Obstacle detected ahead!")
                return True
        except (AttributeError, IndexError, ValueError):
            return False
        return False
    
    def check_if_lost(self):
        """
        Checks if the robot has been lost (high AMCL covariance) for too long.
        Returns True if robot should be considered lost and episode should end.
        """
        if self.current_covariance is None:
            return False
        
        # Get max covariance from tuple (x, y, yaw)
        max_cov = max(self.current_covariance)
        
        # Check if covariance is high
        if max_cov > self.lost_covariance_threshold:
            # Start timer if not already started
            if self.high_covariance_start_time is None:
                self.high_covariance_start_time = rospy.Time.now()
                rospy.logwarn(f"High covariance detected: {max_cov:.3f} (threshold: {self.lost_covariance_threshold})")
            else:
                # Check how long we've been lost
                time_lost = (rospy.Time.now() - self.high_covariance_start_time).to_sec()
                if time_lost >= self.lost_time_threshold:
                    rospy.logerr(f"🤷 ROBOT LOST! High covariance ({max_cov:.3f}) for {time_lost:.1f}s")
                    return True
        else:
            # Covariance is good, reset timer
            if self.high_covariance_start_time is not None:
                rospy.loginfo(f"Covariance recovered: {max_cov:.3f}")
            self.high_covariance_start_time = None
        
        return False

    def check_if_stuck(self):
        """
        Checks if the robot is stuck (hasn't moved significantly in 3 seconds).
        Returns True if robot should be considered stuck and episode should end.
        """
        if self.current_pose is None:
            return False
        
        current_position = (self.current_pose.position.x, self.current_pose.position.y)
        current_time = rospy.Time.now()
        
        # Initialize tracking on first call
        if self.last_position is None or self.last_position_check_time is None:
            self.last_position = current_position
            self.last_position_check_time = current_time
            return False
        
        # Calculate distance moved since last check
        dx = current_position[0] - self.last_position[0]
        dy = current_position[1] - self.last_position[1]
        distance_moved = math.sqrt(dx**2 + dy**2)
        time_elapsed = (current_time - self.last_position_check_time).to_sec()
        
        # Check if stuck (moved very little in 3 seconds)
        if time_elapsed >= self.stuck_time_threshold:
            if distance_moved < self.stuck_distance_threshold:
                rospy.logerr(f"🚫 ROBOT STUCK! Moved only {distance_moved:.3f}m in {time_elapsed:.1f}s")
                return True
            else:
                # Robot has moved enough, reset tracking
                self.last_position = current_position
                self.last_position_check_time = current_time
        
        return False

    def reset_simulation(self, random_start=True):
        if random_start:
            rospy.loginfo(f"Resetting to a random start point from list of {len(self.respawn_points)} options...")
            base_x, base_y, base_yaw = random.choice(self.respawn_points)
            x = base_x + self.grid_x_offset
            y = base_y + self.grid_y_offset
            yaw = base_yaw
        else:
            rospy.loginfo("Resetting to pre-defined start state...")
            x, y, yaw = self.respawn_points[0]
            x += self.grid_x_offset
            y += self.grid_y_offset

        rospy.loginfo(f"Resetting robot to (x={x:.2f}, y={y:.2f}, yaw={yaw:.2f})...")
        rospy.wait_for_service('/gazebo/set_model_state')

        try:
            set_state_srv = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
            state_msg = ModelState(model_name='turtlebot3_waffle_pi')
            state_msg.pose.position.x, state_msg.pose.position.y = x, y
            q = tft.quaternion_from_euler(0, 0, yaw)
            state_msg.pose.orientation.x, state_msg.pose.orientation.y, state_msg.pose.orientation.z, state_msg.pose.orientation.w = q
            set_state_srv(state_msg)
            rospy.sleep(0.5)

            initial_pose_msg = PoseWithCovarianceStamped()
            initial_pose_msg.header.stamp = rospy.Time.now()
            initial_pose_msg.header.frame_id = "map"
            initial_pose_msg.pose.pose = state_msg.pose
            initial_pose_msg.pose.covariance[0] = 0.25
            initial_pose_msg.pose.covariance[7] = 0.25
            initial_pose_msg.pose.covariance[35] = 0.068

            for _ in range(3):
                self.initial_pose_pub.publish(initial_pose_msg)
                rospy.sleep(0.2)

            rospy.sleep(2.0)
            rospy.loginfo("Robot reset complete.")
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call to set model state failed: {e}")

    def execute_action(self, action):
        while self.current_pose is None and not rospy.is_shutdown():
            rospy.logwarn("Waiting for pose in execute_action...")
            rospy.sleep(0.2)

        rospy.logdebug(f"Executing: '{action}'")
        twist = Twist()
        rate = rospy.Rate(50)

        target_yaw = self.action_to_yaw.get(action)
        if target_yaw is None:
            rospy.logerr(f"Unknown action '{action}' in execute_action.")
            return False, False

        current_yaw = self.get_yaw_from_pose(self.current_pose)
        turn_was_required = False

        if abs(normalize_angle(target_yaw - current_yaw)) > self.angle_tolerance:
            turn_was_required = True
            rospy.logdebug(f"Turning from {current_yaw:.2f} to {target_yaw:.2f}")
            while abs(normalize_angle(target_yaw - self.get_yaw_from_pose(self.current_pose))) > self.angle_tolerance:
                if self.qr_goal_detected:
                    rospy.loginfo("GOAL detected mid-turn. Interrupting action.")
                    self.cmd_vel_pub.publish(Twist())  # Stop the robot
                    return True, turn_was_required  # Report success
                if rospy.is_shutdown(): return False, turn_was_required
                error = normalize_angle(target_yaw - self.get_yaw_from_pose(self.current_pose))
                angular_vel = self.heading_kp * error
                twist.angular.z = max(-self.angular_speed, min(self.angular_speed, angular_vel))
                self.cmd_vel_pub.publish(twist)
                rate.sleep()
            twist.angular.z = 0
            self.cmd_vel_pub.publish(twist)
            rospy.sleep(0.1)

        if self.check_for_obstacles():
            rospy.logwarn(f"Obstacle detected after turning to {action}. Aborting move.")
            return False, turn_was_required

        rospy.logdebug(f"Moving {action} (forward)")
        start_time = rospy.Time.now()
        ideal_target_yaw = target_yaw

        while (rospy.Time.now() - start_time).to_sec() < self.forward_duration:
            if self.qr_goal_detected:
                rospy.loginfo("GOAL detected mid-move. Interrupting action.")
                self.cmd_vel_pub.publish(Twist())  # Stop the robot
                return True, turn_was_required  # Report success
            if rospy.is_shutdown(): return False, turn_was_required
            
            # Check for obstacles
            if self.check_for_obstacles():
                self.cmd_vel_pub.publish(Twist())
                rospy.logwarn("Collision detected during forward movement.")
                return False, turn_was_required
            
            # *** ADDED: Check if stuck during movement ***
            if self.check_if_stuck():
                self.cmd_vel_pub.publish(Twist())
                rospy.logerr("Robot stuck during forward movement!")
                return False, turn_was_required
            
            # *** ADDED: Check if lost during movement ***
            if self.check_if_lost():
                self.cmd_vel_pub.publish(Twist())
                rospy.logerr("Robot lost during forward movement!")
                return False, turn_was_required

            heading_error = normalize_angle(ideal_target_yaw - self.get_yaw_from_pose(self.current_pose))
            twist.angular.z = self.heading_kp * heading_error
            twist.linear.x = self.linear_speed
            self.cmd_vel_pub.publish(twist)
            rate.sleep()

        self.cmd_vel_pub.publish(Twist())
        rospy.sleep(0.2)
        return True, turn_was_required

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            q_values = self.q_table[state]
            max_q = max(q_values.values())
            best_actions = [action for action, q in q_values.items() if q == max_q]
            return random.choice(best_actions)

    def get_reward(self, new_state, collision_occurred, turn_was_required):
        # *** MODIFIED: Removed exploration bonus ***
        if collision_occurred:
            return self.collision_penalty
        if new_state == self.goal_state:
            return self.goal_reward

        # Start with the base step penalty
        total_reward = self.step_penalty

        # Add penalty if a turn was required
        if turn_was_required:
            total_reward += self.turn_penalty

        return total_reward

    def run_episode(self, max_steps=150, training=True):

        self.qr_goal_detected = False

        while self.current_state is None and not rospy.is_shutdown():
            rospy.loginfo("Waiting for current state to start episode...")
            rospy.sleep(0.5)

        current_state = self.current_state
        rospy.loginfo(f"--- Starting Episode {len(self.training_log) + 1} from state: {current_state} ---")

        done, step_count, total_reward = False, 0, 0.0
        outcome = "timeout"

        # *** ADDED: Track last action for reverse penalty ***
        last_action = None
        
        # *** ADDED: Reset lost detection at start of episode ***
        self.high_covariance_start_time = None
        
        # *** ADDED: Reset stuck detection at start of episode ***
        self.last_position = None
        self.last_position_check_time = None

        while not done and not rospy.is_shutdown() and step_count < max_steps:
            if current_state is None:
                rospy.logwarn("Robot is off-grid. Ending episode with collision penalty.")
                total_reward += self.collision_penalty
                outcome = "off_grid"
                break

            if training:
                action = self.choose_action(current_state)
            else:
                q_values = self.q_table.get(current_state, {a: 0.0 for a in self.actions})
                if not any(q_values.values()):
                    action = random.choice(self.actions)
                else:
                    action = max(q_values, key=q_values.get)

            # *** ADDED: Check for 180-degree reversal penalty ***
            reverse_penalty = 0.0
            if last_action is not None and action == self.opposite_action[last_action]:
                reverse_penalty = self.reverse_penalty
                rospy.logdebug(
                    f"Applying reverse penalty ({self.reverse_penalty}) for action '{action}' after '{last_action}'.")

            # Update last_action for the next step's check
            last_action = action

            state_before_action = current_state
            action_success, turn_was_required = self.execute_action(action)
            new_state = self.current_state
            collision = not action_success

            # Give ROS 10ms to process any pending callbacks (like qr_callback)
            # that arrived while execute_action() was blocking the thread.
            rospy.sleep(0.01)

            # *** MODIFIED: Check if robot is lost BEFORE calculating reward ***
            # This allows us to treat "lost" exactly like a collision
            is_lost = self.check_if_lost()
            
            if is_lost:
                rospy.logerr("Robot declared LOST due to persistent high covariance!")
                collision = True  # Treat lost as collision
                outcome = "lost"
                done = True
            
            # *** ADDED: Check if robot is stuck (not moving) ***
            is_stuck = self.check_if_stuck()
            
            if is_stuck:
                rospy.logerr("Robot declared STUCK (not moving)!")
                collision = True  # Treat stuck as collision
                outcome = "stuck"
                done = True
            
            reward = self.get_reward(new_state, collision, turn_was_required)

            # *** ADDED: Apply the reversal penalty to the reward ***
            reward += reverse_penalty

            total_reward += reward

            if new_state is None:
                rospy.logwarn("Robot drove off-grid after action.")
                outcome = "off_grid"
                reward = self.collision_penalty  # Ensure final Q-update gets a large penalty
                done = True
            elif new_state == self.goal_state:
                rospy.loginfo("🎉 GOAL REACHED - HARDCODED! 🎉")
                outcome = "goal"
                done = True
            elif self.qr_goal_detected:
                rospy.loginfo("🎉 GOAL REACHED - QR CODE! 🎉")
                outcome = "goal"
                done = True
            elif collision and outcome not in ["lost", "stuck"]:  # Don't override "lost" or "stuck" outcome
                rospy.logwarn("💥 COLLISION! 💥")
                outcome = "collision"
                done = True

            if training:
                old_q = self.q_table[state_before_action][action]
                next_max_q = 0.0
                if not done and new_state is not None:
                    next_max_q = max(self.q_table[new_state].values())

                # Note: 'reward' here already includes the reverse_penalty
                new_q = old_q + self.alpha * (reward + self.gamma * next_max_q - old_q)
                self.q_table[state_before_action][action] = new_q

            current_state = new_state
            step_count += 1
            rospy.logdebug(
                f"Step {step_count}: S={state_before_action}, A={action}, R={reward:.2f}, S'={new_state}, Turn={turn_was_required}")

        rospy.loginfo(
            f"--- Episode Finished. Reason: {outcome}, Steps: {step_count}, Total Reward: {total_reward:.2f} ---")

        if training:
            self.training_log.append({
                'episode': len(self.training_log) + 1,
                'outcome': outcome,
                'steps': step_count,
                'total_reward': total_reward,
                'epsilon': self.epsilon
            })
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        return outcome

    # === Visualization Methods ===

    def publish_grid_visualization(self, event=None):
        grid_marker = Marker()
        grid_marker.header.frame_id = "map"
        grid_marker.ns = "grid_lines"
        grid_marker.type = Marker.LINE_LIST
        grid_marker.action = Marker.ADD
        grid_marker.pose.orientation.w = 1.0
        grid_marker.scale.x = 0.02
        grid_marker.color = ColorRGBA(0.0, 0.8, 1.0, 0.5)
        grid_marker.lifetime = rospy.Duration(0)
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
        marker = Marker()
        marker.header.frame_id = "map"
        marker.ns = "goal_location"
        marker.id = 0
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD
        marker.lifetime = rospy.Duration(0)
        marker.pose.position.x, marker.pose.position.y = self.state_to_coords(self.goal_state)
        marker.pose.position.z = 0.05
        marker.pose.orientation.w = 1.0
        marker.scale.x = self.cell_width * 0.9
        marker.scale.y = self.cell_height * 0.9
        marker.scale.z = 0.1
        marker.color = ColorRGBA(1.0, 0.84, 0.0, 0.7)
        self.goal_marker_pub.publish(marker)

    def publish_covariance_marker(self):
        """Publish covariance as text marker in RViz above the robot."""
        if self.current_pose is None or self.current_covariance is None:
            return
        
        marker = Marker()
        marker.header.frame_id = "base_footprint"  # Robot's frame to follow it
        marker.header.stamp = rospy.Time.now()
        marker.ns = "covariance_text"
        marker.id = 0
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD
        marker.lifetime = rospy.Duration(0.5)  # Refresh every 0.5 seconds
        
        # Position above robot (in robot's frame)
        marker.pose.position.x = 0.0
        marker.pose.position.y = 0.0
        marker.pose.position.z = 0.5  # 0.5m above robot
        marker.pose.orientation.w = 1.0
        
        # Text scale (bigger)
        marker.scale.z = 0.25  # Text height in meters
        
        # Extract covariance values
        cov_x = self.current_covariance[0]
        cov_y = self.current_covariance[1]
        cov_yaw = self.current_covariance[2]
        max_cov = max(cov_x, cov_y, cov_yaw)
        
        # Color based on max covariance (green<0.3, yellow<0.5, red>=0.5)
        if max_cov < 0.3:
            marker.color = ColorRGBA(0.0, 1.0, 0.0, 1.0)  # Green - good localization
        elif max_cov < 0.5:
            marker.color = ColorRGBA(1.0, 1.0, 0.0, 1.0)  # Yellow - moderate
        else:
            marker.color = ColorRGBA(1.0, 0.0, 0.0, 1.0)  # Red - poor/lost
        
        # Create text - just show max value
        marker.text = "Cov: {:.3f}".format(max_cov)
        
        self.covariance_text_pub.publish(marker)

    def publish_policy_visualization(self, event=None):
        policy_markers = MarkerArray()
        marker_id = 0
        clear_marker = Marker()
        clear_marker.header.frame_id = "map"
        clear_marker.ns = "q_policy"
        clear_marker.action = Marker.DELETEALL
        policy_markers.markers.append(clear_marker)

        for state, actions in self.q_table.items():
            if not any(q != 0 for q in actions.values()): continue
            best_action = max(actions, key=actions.get)
            max_q = actions[best_action]
            x_center, y_center = self.state_to_coords(state)

            # --- 1. Arrow Marker (for the action) ---
            arrow_marker = Marker()
            arrow_marker.header.frame_id = "map"
            arrow_marker.header.stamp = rospy.Time.now()
            arrow_marker.ns = "q_policy"
            arrow_marker.id = marker_id
            arrow_marker.action = Marker.ADD
            arrow_marker.lifetime = rospy.Duration(5.5)
            arrow_marker.pose.position.x = x_center
            arrow_marker.pose.position.y = y_center
            arrow_marker.pose.position.z = 0.1
            arrow_marker.type = Marker.ARROW
            arrow_marker.scale.x = self.cell_width * 0.7
            arrow_marker.scale.y = self.cell_width * 0.1
            arrow_marker.scale.z = self.cell_width * 0.1
            if max_q > 0:
                arrow_marker.color = ColorRGBA(0.0, 1.0, 0.0, 0.7)
            elif max_q < 0:
                arrow_marker.color = ColorRGBA(1.0, 0.0, 0.0, 0.7)
            else:
                arrow_marker.color = ColorRGBA(0.5, 0.5, 0.5, 0.7)
            target_yaw = self.action_to_yaw.get(best_action, 0.0)
            q = tft.quaternion_from_euler(0, 0, target_yaw)
            arrow_marker.pose.orientation.x, arrow_marker.pose.orientation.y, arrow_marker.pose.orientation.z, arrow_marker.pose.orientation.w = q
            policy_markers.markers.append(arrow_marker)

            # --- 2. Text Marker (for the Q-value) ---
            text_marker = Marker()
            text_marker.header.frame_id = "map"
            text_marker.header.stamp = rospy.Time.now()
            text_marker.ns = "q_policy"
            text_marker.id = marker_id + 1
            text_marker.action = Marker.ADD
            text_marker.lifetime = rospy.Duration(5.5)
            text_marker.type = Marker.TEXT_VIEW_FACING
            text_marker.pose.position.x = x_center
            text_marker.pose.position.y = y_center
            text_marker.pose.position.z = 0.2
            text_marker.text = f"{max_q:.1f}"
            text_marker.scale.z = 0.2
            text_marker.color = ColorRGBA(1.0, 1.0, 1.0, 0.9)
            policy_markers.markers.append(text_marker)

            marker_id += 2

        self.policy_pub.publish(policy_markers)

    # === Data and Shutdown Methods ===

    def save_q_table(self, episode_num):
        """
        Saves the Q-table and grid metadata to a pickle file
        for a specific episode.
        """
        metadata = {
            'grid_world_origin_x': self.grid_world_origin_x,
            'grid_world_origin_y': self.grid_world_origin_y,
            'grid_world_width': self.grid_world_width,
            'grid_world_height': self.grid_world_height,
            'grid_cols': self.grid_cols,
            'grid_rows': self.grid_rows,
            'cell_width': self.cell_width,
            'cell_height': self.cell_height,
            'goal_state': self.goal_state,
            'actions': self.actions
        }

        save_data = {
            'metadata': metadata,
            'q_table': dict(self.q_table)
        }

        filename = f"q_table_episode_{episode_num:04d}.pkl"
        file_path = os.path.join(self.run_dir, filename)

        try:
            with open(file_path, 'wb') as f:
                pickle.dump(save_data, f)

            if episode_num % 25 == 0 or episode_num == 1:
                rospy.loginfo(f"Q-table saved to {file_path}")

        except Exception as e:
            rospy.logerr(f"Failed to save Q-table for episode {episode_num}: {e}")

    def load_q_table(self, file_path):
        try:
            with open(file_path, 'rb') as f:
                loaded_data = pickle.load(f)

            q_table_data = None
            if isinstance(loaded_data, dict) and 'q_table' in loaded_data and 'metadata' in loaded_data:
                q_table_data = loaded_data['q_table']
                metadata = loaded_data['metadata']
                rospy.loginfo("Loaded Q-table with metadata.")
                if metadata.get('actions') != self.actions:
                    rospy.logwarn("Loaded Q-table has a different action space in its metadata!")
            elif isinstance(loaded_data, dict):
                q_table_data = loaded_data
                rospy.loginfo("Loaded Q-table in old format (no metadata).")
            else:
                raise TypeError("Loaded pickle file contains unrecognized data format.")

            self.q_table = defaultdict(lambda: {action: 0.0 for action in self.actions})
            self.q_table.update(q_table_data)
            rospy.loginfo(f"Q-table successfully loaded from {file_path}")
            return True
        except FileNotFoundError:
            rospy.logerr(f"Q-table file not found at {file_path}. Cannot run policy.")
            return False
        except Exception as e:
            rospy.logerr(f"Failed to load Q-table: {e}")
            return False

    def save_log(self):
        if not self.training_log:
            return
        try:
            pd.DataFrame(self.training_log).to_csv(self.log_path, index=False)
            rospy.loginfo(f"Training log saved to {self.log_path}")
        except Exception as e:
            rospy.logerr(f"Failed to save log: {e}")

    def shutdown(self):
        rospy.loginfo("Shutting down... Stopping robot and saving data.")
        self.cmd_vel_pub.publish(Twist())
        if self.mode == "train":
            self.save_log()
        rospy.sleep(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ROS Q-Learning Agent for Robot Navigation")
    subparsers = parser.add_subparsers(dest='mode', required=True)
    train_parser = subparsers.add_parser('train', help='Train a new Q-learning agent.')
    train_parser.add_argument('-e', '--episodes', type=int, default=100)
    train_parser.add_argument('-l', '--load_file', type=str)
    run_parser = subparsers.add_parser('run_policy', help='Run the learned policy.')
    run_parser.add_argument('q_table_file', type=str)
    args = parser.parse_args(rospy.myargv(argv=sys.argv)[1:])

    agent = None
    try:
        agent = QLearningAgent(mode=args.mode)
        while agent.current_pose is None or agent.current_scan is None:
            rospy.loginfo("Waiting for initial pose and scan data...")
            rospy.sleep(1.0)
            if rospy.is_shutdown():
                raise rospy.ROSInterruptException("Shutdown while waiting for data.")

        if args.mode == "train":
            num_episodes = args.episodes
            rospy.loginfo(f"--- Starting Training for {num_episodes} episodes ---")

            if args.load_file:
                rospy.loginfo(f"Attempting to load Q-table from {args.load_file}...")
                if not agent.load_q_table(args.load_file):
                    rospy.logwarn("Could not load Q-table. Starting from scratch.")
                else:
                    rospy.loginfo("Successfully loaded Q-table to continue training.")

            for episode in range(num_episodes):
                if rospy.is_shutdown(): break

                current_episode_num = len(agent.training_log) + 1
                rospy.loginfo(f"--- Starting Episode {current_episode_num}/{num_episodes} ---")

                agent.reset_simulation(random_start=True)
                agent.run_episode(max_steps=150, training=True)
                rospy.loginfo(f"Epsilon decayed to: {agent.epsilon:.3f}")

                agent.save_q_table(current_episode_num)
                agent.save_log()

            rospy.loginfo("--- Training finished. ---")

        elif args.mode == "run_policy":
            q_table_file = args.q_table_file
            if agent.load_q_table(q_table_file):
                rospy.loginfo("--- Running learned policy (Epsilon=0) ---")
                agent.reset_simulation(random_start=False)
                agent.run_episode(max_steps=150, training=False)
                rospy.loginfo("--- Policy demonstration finished. ---")
            else:
                rospy.logerr(f"Failed to run policy: Q-table not loaded from {q_table_file}")

    except rospy.ROSInterruptException:
        rospy.loginfo("Q-learning node interrupted.")
    except Exception as e:
        rospy.logerr(f"An unhandled exception occurred: {e}")
    finally:
        if agent and agent.cmd_vel_pub:
            agent.cmd_vel_pub.publish(Twist())
        else:
            rospy.Publisher('/cmd_vel', Twist, queue_size=1).publish(Twist())