#!/usr/bin/env python3
"""
Runs the EKF study launch file multiple times with different mocap
covariance scale factors.
"""

import subprocess
import rospkg
from pathlib import Path
import sys

# --- Configuration ---
PACKAGE_NAME = "irobo-project"
LAUNCH_FILE_NAME = "mocap_covariance_study.launch"
STUDY_OUTPUT_DIR_NAME = "mocap_covariance_study"

# Define the covariance scale factors you want to test
COVARIANCE_SCALES = [5000]


# --- End Configuration ---

def main():
    try:
        # 1. Find the package path
        r = rospkg.RosPack()
        package_path = Path(r.get_path(PACKAGE_NAME))
    except rospkg.common.ResourceNotFound:
        print(f"Error: ROS package '{PACKAGE_NAME}' not found.")
        print("Please make sure your environment is sourced.")
        sys.exit(1)

    # 2. Define launch file and output directory paths
    launch_file_path = package_path / "launch" / LAUNCH_FILE_NAME
    output_bag_dir = package_path / "data" / "bags" / STUDY_OUTPUT_DIR_NAME

    if not launch_file_path.exists():
        print(f"Error: Launch file not found at '{launch_file_path}'")
        sys.exit(1)

    # 3. Create the output directory if it doesn't exist
    print(f"Ensuring output directory exists: {output_bag_dir}")
    output_bag_dir.mkdir(parents=True, exist_ok=True)

    print(f"--- Starting Mocap Covariance Study ---")
    print(f"Package: {PACKAGE_NAME}")
    print(f"Launch File: {LAUNCH_FILE_NAME}")
    print(f"Output Directory: {output_bag_dir}")
    print(f"Scale Factors to test: {COVARIANCE_SCALES}")
    print("-" * 40)

    # 4. Loop through each scale factor and run roslaunch
    for i, scale in enumerate(COVARIANCE_SCALES):
        print(f"\n[Run {i + 1}/{len(COVARIANCE_SCALES)}] Starting test with scale_factor = {scale}")

        # Construct the roslaunch command
        command = [
            "roslaunch",
            str(launch_file_path),
            "mode:=mocap",  # Assuming mocap mode for this study
            f"mocap_covar_scale:={scale}"
        ]

        try:
            # Execute the command. This will block until the launch
            # file (and specifically the 'required=true' rosbag play) finishes.
            subprocess.run(command, check=True)
            print(f"[Run {i + 1}/{len(COVARIANCE_SCALES)}] Finished test with scale_factor = {scale}")

        except subprocess.CalledProcessError as e:
            print(f"Error during launch with scale {scale}: {e}")
            print("Stopping study.")
            break
        except KeyboardInterrupt:
            print("\nStudy interrupted by user. Exiting.")
            sys.exit(0)

    print("\n--- Mocap Covariance Study Complete ---")
    print(f"All bag files saved to: {output_bag_dir}")
    print("You can now run the plotting script.")


if __name__ == "__main__":
    main()