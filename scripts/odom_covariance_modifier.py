import rospy
from nav_msgs.msg import Odometry
import numpy as np

odom_pub = None

def odom_callback(msg):
    """
    Callback function to process incoming odometry messages.
    """
    global odom_pub

    odom_with_covariance = msg

    pose_covariance = np.zeros(36)
    pose_covariance[0] = 0
    pose_covariance[7] = 0
    pose_covariance[35] = 0

    odom_with_covariance.pose.covariance = pose_covariance.tolist()

    twist_covariance = np.zeros(36)
    C = 0.1
    twist_covariance[0] = C
    twist_covariance[7] = C
    twist_covariance[35] = 0

    odom_with_covariance.twist.covariance = twist_covariance.tolist()

    if odom_pub is not None:
        odom_pub.publish(odom_with_covariance)


def main():
    global odom_pub

    rospy.init_node('odom_covariance_modifier')
    odom_pub = rospy.Publisher('/odom_with_covariances', Odometry, queue_size=10)
    rospy.Subscriber('/odom', Odometry, odom_callback)
    rospy.loginfo("Odom covariance modifier node started. Republishing /odom with added covariances to /odom_with_covariances.")
    rospy.spin()

if __name__ == '__main__':
    main()