#!/usr/bin/env python

import rospy
import actionlib
import math
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from tf.transformations import quaternion_from_euler
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA
import time  # Used for a small delay


def create_marker(marker_id, wp, frame_id, color):
    """
    Creates a SPHERE Marker message for a given waypoint.
    """
    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = rospy.Time.now()
    marker.ns = "waypoints"
    marker.id = marker_id
    marker.type = Marker.SPHERE
    marker.action = Marker.ADD

    # Set the pose of the marker
    marker.pose.position.x = wp['x']
    marker.pose.position.y = wp['y']
    marker.pose.position.z = 0.0  # Assuming 2D navigation
    marker.pose.orientation.x = 0.0
    marker.pose.orientation.y = 0.0
    marker.pose.orientation.z = 0.0
    marker.pose.orientation.w = 1.0

    # Set the scale of the marker (e.g., 30cm sphere)
    marker.scale.x = 0.3
    marker.scale.y = 0.3
    marker.scale.z = 0.3

    # Set the color
    marker.color = color

    # Set the lifetime (0 means forever)
    marker.lifetime = rospy.Duration(0)

    return marker


def visit_waypoints():
    """
    Initializes the node, visualizes waypoints in RViz,
    and sends the waypoints as goals to move_base.
    """

    # 1. Initialize the ROS node
    rospy.init_node('waypoint_navigator')

    # 2. Create an action client to connect to the 'move_base' server
    client = actionlib.SimpleActionClient('move_base', MoveBaseAction)

    # 3. Create a publisher for RViz markers
    marker_pub = rospy.Publisher('/waypoint_markers', MarkerArray, queue_size=10)

    # 4. Wait for the action server to come up
    rospy.loginfo("Waiting for move_base action server...")
    client.wait_for_server()
    rospy.loginfo("move_base action server found!")

    # 5. Define your 4 hardcoded waypoints
    waypoints = [
        {'x': -1.5, 'y': 0.5, 'yaw': 1.57},
        {'x': -1.5, 'y': 4, 'yaw': -1.57},
        {'x': 3.2, 'y': 1.2, 'yaw': -1.57},
        {'x': 1.3, 'y': 3.0, 'yaw': 1.57}
    ]

    # Define the coordinate frame
    frame_id = "map"

    # Define colors
    COLOR_RED = ColorRGBA(1.0, 0.0, 0.0, 1.0)  # Opaque Red
    COLOR_GREEN = ColorRGBA(0.0, 1.0, 0.0, 1.0)  # Opaque Green

    # 6. Prepare the initial MarkerArray
    marker_array = MarkerArray()
    markers_list = []
    for i, wp in enumerate(waypoints):
        marker = create_marker(i, wp, frame_id, COLOR_RED)
        markers_list.append(marker)

    marker_array.markers = markers_list

    # Give RViz time to subscribe to the topic
    rospy.sleep(1.0)

    # Publish the initial red markers
    marker_pub.publish(marker_array)
    rospy.loginfo("Published initial RED waypoint markers to RViz.")
    rospy.loginfo("Add a MarkerArray display in RViz on topic '/waypoint_markers' to see them.")

    # 7. Loop through all waypoints
    for i, wp in enumerate(waypoints):

        rospy.loginfo(f"Sending waypoint {i + 1}/{len(waypoints)}: (x={wp['x']}, y={wp['y']}, yaw={wp['yaw']:.2f})...")

        # 8. Create a MoveBaseGoal object
        goal = MoveBaseGoal()

        # 9. Set the goal's target_pose header
        goal.target_pose.header.frame_id = frame_id
        goal.target_pose.header.stamp = rospy.Time.now()

        # 10. Set the goal's position
        goal.target_pose.pose.position.x = wp['x']
        goal.target_pose.pose.position.y = wp['y']
        goal.target_pose.pose.position.z = 0.0  # 2D navigation

        # 11. Convert yaw to quaternion and set the goal's orientation
        q = quaternion_from_euler(0, 0, wp['yaw'])  # (roll, pitch, yaw)
        goal.target_pose.pose.orientation.x = q[0]
        goal.target_pose.pose.orientation.y = q[1]
        goal.target_pose.pose.orientation.z = q[2]
        goal.target_pose.pose.orientation.w = q[3]

        # 12. Send the goal to the action server
        client.send_goal(goal)

        # 13. Wait for the server to finish performing the action
        client.wait_for_result()

        # 14. Check the result
        state = client.get_state()
        if state == actionlib.GoalStatus.SUCCEEDED:
            rospy.loginfo(f"Successfully reached waypoint {i + 1}!")

            # 15. Update the marker to GREEN
            rospy.loginfo(f"Updating marker {i} to GREEN.")
            markers_list[i].color = COLOR_GREEN
            marker_array.markers = markers_list  # Re-assign the list
            marker_pub.publish(marker_array)  # Publish the updated array

        else:
            rospy.logwarn(f"Failed to reach waypoint {i + 1}. State: {state}")
            # The marker will remain RED

    rospy.loginfo("All waypoints visited.")


if __name__ == '__main__':
    try:
        visit_waypoints()
    except rospy.ROSInterruptException:
        rospy.loginfo("Navigation interrupted.")