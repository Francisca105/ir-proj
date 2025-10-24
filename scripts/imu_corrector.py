import rospy
from sensor_msgs.msg import Imu
from tf.transformations import quaternion_inverse, quaternion_multiply


class ImuCorrector:
    """
    Correct constant orientation offset from IMU
    """

    def __init__(self):
        rospy.init_node('imu_corrector_node', anonymous=True)

        self.orientation_offset_inv = None
        self.is_first_message = True

        self.pub = rospy.Publisher('imu_corrected', Imu, queue_size=10)

        self.sub = rospy.Subscriber('imu', Imu, self.imu_callback)

        rospy.loginfo("IMU Corrector node started. Waiting for first message to capture offset...")

    def imu_callback(self, msg):
        if self.is_first_message:
            initial_orientation = [
                msg.orientation.x,
                msg.orientation.y,
                msg.orientation.z,
                msg.orientation.w
            ]

            self.orientation_offset_inv = quaternion_inverse(initial_orientation)
            self.is_first_message = False

            rospy.loginfo("IMU offset captured")
            rospy.loginfo("Offset (x,y,z,w): %s", initial_orientation)

        current_orientation = [
            msg.orientation.x,
            msg.orientation.y,
            msg.orientation.z,
            msg.orientation.w
        ]

        # Correct the orientation
        corrected_orientation_list = quaternion_multiply(
            self.orientation_offset_inv,
            current_orientation
        )

        corrected_msg = msg

        corrected_msg.orientation.x = corrected_orientation_list[0]
        corrected_msg.orientation.y = corrected_orientation_list[1]
        corrected_msg.orientation.z = corrected_orientation_list[2]
        corrected_msg.orientation.w = corrected_orientation_list[3]

        self.pub.publish(corrected_msg)


if __name__ == '__main__':
    try:
        ImuCorrector()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass