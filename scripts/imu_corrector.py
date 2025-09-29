#!/usr/bin/env python3

import rospy
from sensor_msgs.msg import Imu
from tf.transformations import quaternion_inverse, quaternion_multiply


class ImuCorrector:
    """
    A ROS node to correct a constant orientation offset from an IMU sensor.
    """

    def __init__(self):
        """
        Initializes the ROS node, publishers, and subscribers.
        """
        rospy.init_node('imu_corrector_node', anonymous=True)

        # The inverse of the initial orientation quaternion. Calculated on the first message.
        self.orientation_offset_inv = None
        self.is_first_message = True

        # Publisher for the corrected IMU data
        self.pub = rospy.Publisher('imu_corrected', Imu, queue_size=10)

        # Subscriber to the raw IMU data
        # Note: 'imu_in' is a placeholder remapped by the launch file.
        self.sub = rospy.Subscriber('imu', Imu, self.imu_callback)

        rospy.loginfo("IMU Correcter node started. Waiting for first message to capture offset...")

    def imu_callback(self, msg):
        """
        Callback function to process incoming IMU messages.
        """
        # --- Capture the offset from the very first message ---
        if self.is_first_message:
            # Get the initial orientation as a list [x, y, z, w]
            initial_orientation = [
                msg.orientation.x,
                msg.orientation.y,
                msg.orientation.z,
                msg.orientation.w
            ]

            # Calculate the inverse of this quaternion
            self.orientation_offset_inv = quaternion_inverse(initial_orientation)
            self.is_first_message = False

            rospy.loginfo("IMU offset captured and correction is now active.")
            rospy.loginfo("Offset (x,y,z,w): %s", initial_orientation)

        # --- Apply the correction to the current orientation ---
        # Get the current orientation as a list [x, y, z, w]
        current_orientation = [
            msg.orientation.x,
            msg.orientation.y,
            msg.orientation.z,
            msg.orientation.w
        ]

        # The core logic: Corrected_Orientation = Inverse_Offset * Current_Orientation
        # The multiplication order is crucial for quaternions.
        corrected_orientation_list = quaternion_multiply(
            self.orientation_offset_inv,
            current_orientation
        )

        # --- Create and publish the new message ---
        corrected_msg = msg  # Start with a copy of the original message

        # Update the orientation with the corrected values
        corrected_msg.orientation.x = corrected_orientation_list[0]
        corrected_msg.orientation.y = corrected_orientation_list[1]
        corrected_msg.orientation.z = corrected_orientation_list[2]
        corrected_msg.orientation.w = corrected_orientation_list[3]

        # Publish the corrected message
        self.pub.publish(corrected_msg)


if __name__ == '__main__':
    try:
        ImuCorrector()
        rospy.spin()  # Keeps the node running until shutdown
    except rospy.ROSInterruptException:
        pass