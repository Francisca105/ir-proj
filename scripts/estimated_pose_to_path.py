import rospy
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped


class PoseToPathConverter:
    def __init__(self):
        rospy.init_node('pose_to_path_converter')

        self.odom_path_pub = rospy.Publisher('/estimated_path', Path, queue_size=10)
        rospy.Subscriber('/odometry/filtered/global', Odometry, self.odom_callback)
        self.odom_path = Path()
        self.odom_path.header.frame_id = "map"

        self.amcl_path_pub = rospy.Publisher('/amcl_path', Path, queue_size=10)
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self.amcl_callback)
        self.amcl_path = Path()
        self.amcl_path.header.frame_id = "map"

    def odom_callback(self, msg):
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose = msg.pose.pose

        self.odom_path.poses.append(pose)
        self.odom_path.header.stamp = rospy.Time.now()
        self.odom_path_pub.publish(self.odom_path)

    def amcl_callback(self, msg):
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose = msg.pose.pose

        self.amcl_path.poses.append(pose)
        self.amcl_path.header.stamp = rospy.Time.now()
        self.amcl_path_pub.publish(self.amcl_path)


if __name__ == '__main__':
    try:
        PoseToPathConverter()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass