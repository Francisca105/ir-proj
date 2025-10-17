#!/usr/bin/env python

import rospy
import actionlib
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from geometry_msgs.msg import Pose, PoseStamped, Point, Quaternion

def movebase_client(waypoints):
    client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
    client.wait_for_server()

    for i, pose in enumerate(waypoints):
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = "map"
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose = pose

        rospy.loginfo("Navigating to waypoint %d...", i+1)
        client.send_goal(goal)
        client.wait_for_result()  # Optionally set timeout here

        if client.get_state() == actionlib.GoalStatus.SUCCEEDED:
            rospy.loginfo("Reached waypoint %d successfully!", i+1)
        else:
            rospy.logwarn("Failed to reach waypoint %d.", i+1)

if __name__ == '__main__':
    rospy.init_node('turtlebot3_waypoint_nav')

    # Define list of waypoints as Pose()
    waypoints = [
        Pose(Point(0.0, 0.0, 0.0), Quaternion(0, 0, 0, 1)),
        Pose(Point(1.5, 0.0, 0.0), Quaternion(0, 0, 0, 1)),
        Pose(Point(1.5, 1.5, 0.0), Quaternion(0, 0, 0, 1)),
        Pose(Point(0.0, 1.5, 0.0), Quaternion(0, 0, 0, 1)),
    ]

    movebase_client(waypoints)
    rospy.loginfo("All waypoints processed.")