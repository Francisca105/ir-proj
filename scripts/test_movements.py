#!/usr/bin/env python3

"""
test_movements.py

Simple test script to verify robot movement actions work correctly.
Executes a fixed sequence: turn_right, forward, forward, forward, turn_right
"""

import rospy
import tf.transformations as tft
import math
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
from sensor_msgs.msg import LaserScan


def normalize_angle(angle):
    """Normalize an angle to the range [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class MovementTester:
    def __init__(self):
        rospy.init_node('movement_tester', anonymous=True)
        
        self.current_pose = None
        self.current_scan = None
        
        # Publishers and Subscribers
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self.pose_callback)
        rospy.Subscriber('/scan', LaserScan, self.scan_callback)
        
        # Movement parameters
        self.max_linear_speed = 0.15
        self.max_angular_speed = 0.5
        self.kp_angular = 1.5
        self.kp_linear = 0.5
        self.distance_tolerance = 0.05
        self.angle_tolerance = 0.1
        
        rospy.loginfo("Movement Tester initialized. Waiting for pose...")
        
    def pose_callback(self, msg):
        self.current_pose = msg.pose.pose
        
    def scan_callback(self, msg):
        self.current_scan = msg
        
    def get_yaw_from_pose(self, pose):
        orientation_q = pose.orientation
        _, _, yaw = tft.euler_from_quaternion([orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w])
        return yaw
    
    def turn_right(self):
        """Turn right 90 degrees."""
        rospy.loginfo("Executing: TURN RIGHT")
        if self.current_pose is None:
            rospy.logwarn("No pose available!")
            return
            
        current_yaw = self.get_yaw_from_pose(self.current_pose)
        angle = -math.pi / 2  # Turn right = negative rotation
        target_yaw = normalize_angle(current_yaw + angle)
        
        twist = Twist()
        rate = rospy.Rate(10)
        timeout = rospy.Time.now() + rospy.Duration(10.0)  # 10 second timeout
        
        while not rospy.is_shutdown() and rospy.Time.now() < timeout:
            current_yaw = self.get_yaw_from_pose(self.current_pose)
            error = normalize_angle(target_yaw - current_yaw)
            
            if abs(error) < self.angle_tolerance:
                rospy.loginfo("Turn complete!")
                break
                
            twist.angular.z = max(-self.max_angular_speed, min(self.max_angular_speed, self.kp_angular * error))
            self.cmd_vel_pub.publish(twist)
            rate.sleep()
        
        # Stop
        self.cmd_vel_pub.publish(Twist())
        rospy.sleep(0.5)
        rospy.loginfo(f"Final yaw: {self.get_yaw_from_pose(self.current_pose):.2f} rad")
    
    def move_forward(self):
        """Move forward approximately 1 meter."""
        rospy.loginfo("Executing: MOVE FORWARD")
        if self.current_pose is None:
            rospy.logwarn("No pose available!")
            return
            
        # Record starting position
        start_x = self.current_pose.position.x
        start_y = self.current_pose.position.y
        current_yaw = self.get_yaw_from_pose(self.current_pose)
        
        # Calculate target position (1 meter ahead)
        target_x = start_x + 1.0 * math.cos(current_yaw)
        target_y = start_y + 1.0 * math.sin(current_yaw)
        
        rospy.loginfo(f"Moving from ({start_x:.2f}, {start_y:.2f}) to ({target_x:.2f}, {target_y:.2f})")
        
        twist = Twist()
        rate = rospy.Rate(10)
        timeout = rospy.Time.now() + rospy.Duration(15.0)  # 15 second timeout
        
        while not rospy.is_shutdown() and rospy.Time.now() < timeout:
            current_x = self.current_pose.position.x
            current_y = self.current_pose.position.y
            current_yaw = self.get_yaw_from_pose(self.current_pose)
            
            distance_error = math.sqrt((target_x - current_x) ** 2 + (target_y - current_y) ** 2)
            
            if distance_error < self.distance_tolerance:
                rospy.loginfo(f"Target reached! Distance error: {distance_error:.3f}m")
                break
            
            # Calculate angle to target
            angle_to_target = math.atan2(target_y - current_y, target_x - current_x)
            angle_error = normalize_angle(angle_to_target - current_yaw)
            
            # Set velocities with proportional control
            twist.linear.x = max(0, min(self.max_linear_speed, self.kp_linear * distance_error))
            twist.angular.z = max(-self.max_angular_speed, min(self.max_angular_speed, self.kp_angular * angle_error))
            
            self.cmd_vel_pub.publish(twist)
            rate.sleep()
        
        # Stop
        self.cmd_vel_pub.publish(Twist())
        rospy.sleep(0.5)
        
        # Report final position
        final_x = self.current_pose.position.x
        final_y = self.current_pose.position.y
        distance_traveled = math.sqrt((final_x - start_x) ** 2 + (final_y - start_y) ** 2)
        rospy.loginfo(f"Movement complete. Traveled {distance_traveled:.2f}m")
    
    def run_test_sequence(self):
        """Run the test sequence: turn_right, forward x3, turn_right."""
        # Wait for initial pose
        while self.current_pose is None and not rospy.is_shutdown():
            rospy.sleep(0.1)
        
        rospy.loginfo("=" * 60)
        rospy.loginfo("Starting test sequence:")
        rospy.loginfo("2. Move forward")
        rospy.loginfo("3. Move forward")
        rospy.loginfo("4. Move forward")
        rospy.loginfo("5. Turn right")
        rospy.loginfo("=" * 60)
        
        rospy.sleep(2.0)  # Give time to read
        
        self.move_forward()
        rospy.sleep(1.0)
        
        self.move_forward()
        rospy.sleep(1.0)
        
        self.move_forward()
        rospy.sleep(1.0)
        
        self.turn_right()
        
        rospy.loginfo("=" * 60)
        rospy.loginfo("Test sequence complete!")
        rospy.loginfo("=" * 60)


if __name__ == '__main__':
    try:
        tester = MovementTester()
        tester.run_test_sequence()
    except rospy.ROSInterruptException:
        pass
