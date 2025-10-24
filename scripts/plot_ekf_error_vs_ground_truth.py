#!/usr/bin/env python3
"""
Analyzes EKF performance from a single rosbag.

This script processes a rosbag file to compare the EKF's odometry estimate
(/odometry/filtered) against a ground truth source (/mocap_pose).

It calculates the 2D position error and generates a single plot showing the
error over time against the EKF's ±1-sigma uncertainty bounds. An optional
--ymax argument can be used to set a fixed upper limit for the y-axis.
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import rosbag

# --- Plotting Configuration ---
# Set a visually appealing and publication-quality plot style.
plt.style.use('seaborn-whitegrid')
plt.rcParams.update({
    'figure.figsize': (12, 7),
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 12,
})


def extract_synchronized_data(bag_path: Path) -> Optional[Dict[str, Any]]:
    """
    Extracts and synchronizes EKF estimates and ground truth data from a rosbag.

    Args:
        bag_path: The path to the rosbag file.

    Returns:
        A dictionary containing synchronized timestamps, errors, and uncertainties,
        or None if data extraction fails.
    """
    print(f"-> Processing '{bag_path.name}'...")
    gt_poses = {}
    try:
        # First pass: cache all ground truth messages by timestamp.
        with rosbag.Bag(bag_path, 'r') as bag:
            for _, msg, _ in bag.read_messages(topics=['/mocap_pose']):
                time_key = msg.header.stamp.to_nsec()
                gt_poses[time_key] = (msg.pose.pose.position.x, msg.pose.pose.position.y)

        if not gt_poses:
            print("   - Warning: No ground truth messages (/mocap_pose) found.")
            return None

        # Second pass: process EKF messages and find the closest ground truth.
        timestamps, errors, uncertainties = [], [], []
        gt_time_keys = list(gt_poses.keys())

        with rosbag.Bag(bag_path, 'r') as bag:
            for _, msg, _ in bag.read_messages(topics=['/odometry/filtered/global']):
                est_time_key = msg.header.stamp.to_nsec()

                # Find the closest ground truth timestamp by minimizing the absolute difference.
                closest_gt_time = min(gt_time_keys, key=lambda k: abs(k - est_time_key))

                # Synchronize if timestamps are within a 100ms tolerance.
                if abs(closest_gt_time - est_time_key) < 1e8:
                    gt_x, gt_y = gt_poses[closest_gt_time]
                    est_pose = msg.pose.pose

                    # Calculate the 2D Euclidean distance error.
                    error = np.sqrt((est_pose.position.x - gt_x) ** 2 + (est_pose.position.y - gt_y) ** 2)

                    # Calculate position uncertainty as sqrt(var_x + var_y).
                    cov = msg.pose.covariance
                    uncertainty = np.sqrt(cov[0] + cov[7])

                    timestamps.append(msg.header.stamp.to_sec())
                    errors.append(error)
                    uncertainties.append(uncertainty)

    except rosbag.bag.ROSBagUnindexedException:
        print(f"   - Error: Bag file '{bag_path.name}' is unindexed. Please run 'rosbag reindex {bag_path}'")
        return None
    except Exception as e:
        print(f"   - An unexpected error occurred: {e}")
        return None

    if not timestamps:
        print("   - Warning: No synchronized EKF and ground truth data found.")
        return None

    # Normalize timestamps to start from zero for a cleaner plot.
    timestamps = np.array(timestamps)
    timestamps -= timestamps[0]

    return {
        "name": bag_path.stem,
        "timestamps": timestamps,
        "errors": np.array(errors),
        "uncertainty": np.array(uncertainties),
    }


def plot_error_with_uncertainty(data: Dict[str, Any], output_path: Path, ymax_limit: Optional[float] = None):
    """
    Generates a plot of the absolute position error against its ±1-sigma uncertainty bounds.

    Args:
        data: A dictionary containing the processed data from the bag.
        output_path: The file path to save the generated plot.
        ymax_limit: An optional fixed upper limit for the y-axis.
    """
    fig, ax = plt.subplots(constrained_layout=True)

    ts = data["timestamps"]
    err = data["errors"]
    uncert = data["uncertainty"]  # This is 1-sigma

    # Plot the ±1-sigma uncertainty band centered around y=0.
    ax.fill_between(
        ts,
        0,
        uncert,
        alpha=0.3,
        color="#D55E00",
        label="1σ Uncertainty Bound"
    )

    # Plot the absolute position error on top.
    ax.plot(ts, err, label="Absolute Position Error", color="#0072B2", linewidth=2.0)

    #ax.set_title(f"EKF Position Error Analysis: {data['name']}", weight='bold')
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (m)")
    ax.set_xlim(0, ts[-1])
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Set a fixed y-axis maximum if the user provided one.
    # Otherwise, Matplotlib will auto-scale the axis.
    if ymax_limit is not None:
        ax.set_ylim(0, ymax_limit)

    ax.legend()

    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Plot saved to '{output_path}'")


def main():
    """
    Main execution function. Parses arguments, extracts data, and generates a plot.
    """
    parser = argparse.ArgumentParser(description="Analyze EKF performance from a single rosbag.")
    parser.add_argument("bag_file", type=Path, help="Path to the rosbag file to analyze.")
    parser.add_argument(
        "--ymax",
        type=float,
        default=None,
        help="Set a fixed maximum for the y-axis (e.g., --ymax 0.5)."
    )
    args = parser.parse_args()

    bag_path: Path = args.bag_file
    if not bag_path.exists():
        print(f"Error: Bag file not found at '{bag_path}'")
        return

    # Extract and process data from the bag file.
    plot_data = extract_synchronized_data(bag_path)

    if plot_data:
        # --- Define output path relative to the script's location ---
        # Get the directory where the script file is located.
        script_dir = Path(__file__).resolve().parent
        # Define the output folder relative to the script's folder.
        output_dir = script_dir / "../data/plots"
        # Create the directory if it doesn't already exist.
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{plot_data['name']}_error_plot_{timestamp}.png"
        output_path = output_dir / output_filename

        plot_error_with_uncertainty(plot_data, output_path, ymax_limit=args.ymax)
        print("\nAnalysis complete. ✨")


if __name__ == '__main__':
    main()