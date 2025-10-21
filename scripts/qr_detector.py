#!/usr/bin/env python3

import rospy
import cv2
import pyzbar.pyzbar as pyzbar
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from std_msgs.msg import Bool


class QRDetector:
    def __init__(self):
        rospy.init_node('qr_detector', anonymous=True)

        # --- Parameters ---
        # The text content of your goal QR code
        self.goal_qr_content = rospy.get_param("~qr_content", "GOAL")
        # The minimum pixel width/height to consider "at goal"
        self.size_threshold = rospy.get_param("~size_threshold", 120)
        # Camera topic
        self.image_topic = rospy.get_param("~image_topic", "/camera/rgb/image_raw")

        # --- Internal ---
        self.bridge = CvBridge()
        self.last_detection_status = False

        # --- Publishers & Subscribers ---
        # We latch the publisher so a new subscriber always gets the last msg
        self.goal_pub = rospy.Publisher('/qr_goal_detected', Bool, queue_size=1, latch=True)
        self.image_sub = rospy.Subscriber(self.image_topic, Image, self.image_callback)

        # Publish initial "False" state
        self.goal_pub.publish(Bool(data=False))
        rospy.loginfo(f"QR Detector started. Looking for '{self.goal_qr_content}' with size > {self.size_threshold}px")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            rospy.logerr(f"CvBridge Error: {e}")
            return

        barcodes = pyzbar.decode(cv_image)
        goal_found = False


        for barcode in barcodes:
            # 1. Check the content
            barcode_data = barcode.data.decode("utf-8")
            if barcode_data == self.goal_qr_content:

                # 2. Check the size
                (x, y, w, h) = barcode.rect
                rospy.logdebug(f"Found goal QR, size: {w}x{h}")
                if w >= self.size_threshold or h >= self.size_threshold:
                    goal_found = True
                    # Optional: Draw a box on the image for debugging
                    # cv2.rectangle(cv_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    break

        # Only publish if the status changes
        if goal_found and not self.last_detection_status:
            rospy.loginfo("--- GOAL QR DETECTED (AT GOAL) ---")
            self.goal_pub.publish(Bool(data=True))
            self.last_detection_status = True
        elif not goal_found and self.last_detection_status:
            rospy.loginfo("--- Goal QR lost ---")
            self.goal_pub.publish(Bool(data=False))
            self.last_detection_status = False


if __name__ == '__main__':
    try:
        QRDetector()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        cv2.destroyAllWindows()