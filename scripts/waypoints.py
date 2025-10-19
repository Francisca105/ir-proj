#!/usr/bin/env python

import rospy
import actionlib
import math
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from tf.transformations import quaternion_from_euler  # Helper function to convert angles to quaternions


def visit_waypoints():
    """
    Initializes the node and sends a series of hardcoded waypoints to move_base.
    """

    # 1. Initialize the ROS node
    rospy.init_node('waypoint_navigator')

    # 2. Create an action client to connect to the 'move_base' server
    # The 'move_base' name is the standard for this action server
    client = actionlib.SimpleActionClient('move_base', MoveBaseAction)

    # 3. Wait for the action server to come up
    rospy.loginfo("Waiting for move_base action server...")
    client.wait_for_server()
    rospy.loginfo("move_base action server found!")

    # 4. Define your 4 hardcoded waypoints
    # The format is: {'x': x_pos, 'y': y_pos, 'yaw': yaw_angle_in_radians}
    # A yaw of 0.0 means facing forward (along the map's x-axis)
    # A yaw of math.pi/2 (1.57) means a 90-degree left turn.
    # A yaw of math.pi (3.14) means a 180-degree turn.
    # A yaw of -math.pi/2 (-1.57) means a 90-degree right turn.

    waypoints = [
        {'x': 1.0, 'y': 0.5, 'yaw': 0.0},  # Waypoint 1: 1m forward, 0.5m left, facing forward
        {'x': 2.0, 'y': -0.5, 'yaw': -1.57},  # Waypoint 2: 2m forward, 0.5m right, facing right
        {'x': 1.0, 'y': -1.0, 'yaw': 3.14},  # Waypoint 3: 1m forward, 1m right, facing backward
        {'x': 0.0, 'y': 0.0, 'yaw': 1.57}  # Waypoint 4: Back to origin, facing left
    ]

    # Define the coordinate frame (usually 'map' for navigation)
    frame_id = "map"

    # 5. Loop through all waypoints
    for i, wp in enumerate(waypoints):

        rospy.loginfo(f"Sending waypoint {i + 1}/{len(waypoints)}: (x={wp['x']}, y={wp['y']}, yaw={wp['yaw']:.2f})...")

        # 6. Create a MoveBaseGoal object
        goal = MoveBaseGoal()

        # 7. Set the goal's target_pose header
        goal.target_pose.header.frame_id = frame_id
        goal.target_pose.header.stamp = rospy.Time.now()

        # 8. Set the goal's position
        goal.target_pose.pose.position.x = wp['x']
        goal.target_pose.pose.position.y = wp['y']
        goal.target_pose.pose.position.z = 0.0  # 2D navigation

        # 9. Convert yaw to quaternion and set the goal's orientation
        q = quaternion_from_euler(0, 0, wp['yaw'])  # (roll, pitch, yaw)
        goal.target_pose.pose.orientation.x = q[0]
        goal.target_pose.pose.orientation.y = q[1]
        goal.target_pose.pose.orientation.z = q[2]
        goal.target_pose.pose.orientation.w = q[3]

        # 10. Send the goal to the action server
        client.send_goal(goal)

        # 11. Wait for the server to finish performing the action
        # This will block the script until move_base reports a result
        client.wait_for_result()

        # 12. Check the result
        state = client.get_state()
        if state == actionlib.GoalStatus.SUCCEEDED:
            rospy.loginfo(f"Successfully reached waypoint {i + 1}!")
        else:
            rospy.logwarn(f"Failed to reach waypoint {i + 1}. State: {state}")
            # You could choose to break the loop here if one fails
            # break

    rospy.loginfo("All waypoints visited.")


if __name__ == '__main__':
    try:
        visit_waypoints()
    except rospy.ROSInterruptException:
        rospy.loginfo("Navigation interrupted.")