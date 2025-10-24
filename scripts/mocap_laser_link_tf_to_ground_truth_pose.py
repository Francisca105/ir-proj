import rospy
import tf2_ros
from geometry_msgs.msg import PoseWithCovarianceStamped
import numpy as np


def main():
    rospy.init_node('laser_tf_to_pose_publisher')

    pose_publisher = rospy.Publisher('/mocap_pose', PoseWithCovarianceStamped, queue_size=10)

    tf_buffer = tf2_ros.Buffer()
    _listener = tf2_ros.TransformListener(tf_buffer)

    cov_x = rospy.get_param('~cov_x', 0.0001)
    cov_y = rospy.get_param('~cov_y', 0.0001)
    cov_yaw = rospy.get_param('~cov_yaw', 0.0003)

    rospy.loginfo(f"Setting Mocap Covariance: [x: {cov_x}, y: {cov_y}, yaw: {cov_yaw}]")

    # Set the publishing rate to 1 Hz
    rate = rospy.Rate(1.0)
    rospy.loginfo("Starting Laser TF to Pose converter...")

    while not rospy.is_shutdown():
        try:
            trans = tf_buffer.lookup_transform('map', 'mocap_laser_link', rospy.Time(0))

            pose_msg = PoseWithCovarianceStamped()

            pose_msg.header.stamp = trans.header.stamp
            pose_msg.header.frame_id = 'map'  # The pose is expressed in the map frame

            pose_msg.pose.pose.position.x = trans.transform.translation.x
            pose_msg.pose.pose.position.y = trans.transform.translation.y
            pose_msg.pose.pose.position.z = 0.0
            pose_msg.pose.pose.orientation = trans.transform.rotation

            covariance = np.zeros(36)
            covariance[0] = cov_x  # Variance in X (meters^2)
            covariance[7] = cov_y  # Variance in Y (meters^2)
            covariance[35] = cov_yaw  # Variance in Yaw (radians^2)
            pose_msg.pose.covariance = covariance.tolist()

            pose_publisher.publish(pose_msg)

        except Exception as e:
            rospy.logwarn("Failed to get transform: %s", e)
            continue

        rate.sleep()


if __name__ == '__main__':
    main()