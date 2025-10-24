import rospy
from sensor_msgs.msg import Imu
import numpy as np

imu_pub = None

def imu_callback(msg):
    """
    Callback function to process incoming IMU messages.
    """
    global imu_pub

    imu_with_covariance = msg

    orientation_cov = np.array(imu_with_covariance.orientation_covariance)
    angular_velocity_cov = np.array(imu_with_covariance.angular_velocity_covariance)
    linear_acceleration_cov = np.array(imu_with_covariance.linear_acceleration_covariance)

    # orientation_cov[8] = 0.0025  # Variance for Yaw
    # angular_velocity_cov[8] = 2  # ONLY change V Yaw variance

    imu_with_covariance.orientation_covariance = orientation_cov.tolist()
    imu_with_covariance.angular_velocity_covariance = angular_velocity_cov.tolist()

    if imu_pub is not None:
        imu_pub.publish(imu_with_covariance)


def main():
    global imu_pub

    rospy.init_node('imu_covariance_modifier')
    imu_pub = rospy.Publisher('/imu_corrected_with_covariances', Imu, queue_size=10)
    rospy.Subscriber('/imu_corrected', Imu, imu_callback)
    rospy.loginfo("IMU covariance modifier node started.")
    rospy.spin()

if __name__ == '__main__':
    main()