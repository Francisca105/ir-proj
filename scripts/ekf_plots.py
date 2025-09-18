#!/usr/bin/env python3
"""
Analyzes EKF performance from one or more rosbags.

This script processes rosbag files to compare EKF odometry estimates
(/odometry/filtered) against a ground truth source (/mocap_pose).
It calculates the 2D position error and plots it against the EKF's
reported uncertainty (3-sigma bounds).

The script generates and saves individual plots for each bag file, as well
as a master plot comparing all runs.
"""

import rosbag
import numpy as np
import matplotlib.pyplot as plt
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Any

# Set a visually appealing and publication-quality plot style
plt.style.use('seaborn-whitegrid')
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 12


def extract_data_from_bag(bag_path: Path) -> Optional[Dict[str, Any]]:
    """Extracts and synchronizes EKF estimates and ground truth data from a bag."""
    print(f"-> Processing '{bag_path.name}'...")
    gt_poses = {}
    try:
        with rosbag.Bag(bag_path, 'r') as bag:
            for topic, msg, t in bag.read_messages(topics=['/mocap_pose']):
                time_key = msg.header.stamp.to_nsec()
                gt_poses[time_key] = (msg.pose.pose.position.x, msg.pose.pose.position.y)

        if not gt_poses:
            print(f"   - Warning: No ground truth messages found in {bag_path.name}.")
            return None

        timestamps, errors, uncertainties = [], [], []
        with rosbag.Bag(bag_path, 'r') as bag:
            for topic, msg, t in bag.read_messages(topics=['/odometry/filtered']):
                est_time_key = msg.header.stamp.to_nsec()

                # Find the closest ground truth timestamp
                closest_gt_time = min(gt_poses.keys(), key=lambda k: abs(k - est_time_key))

                # Synchronize if timestamps are within 0.1 seconds
                if abs(closest_gt_time - est_time_key) < 1e8:
                    gt_x, gt_y = gt_poses[closest_gt_time]
                    est_pose = msg.pose.pose

                    error = np.sqrt((est_pose.position.x - gt_x) ** 2 + (est_pose.position.y - gt_y) ** 2)

                    cov = msg.pose.covariance
                    uncertainty = np.sqrt(cov[0] + cov[7])  # sqrt(var_x + var_y)

                    timestamps.append(msg.header.stamp.to_sec())
                    errors.append(error)
                    uncertainties.append(uncertainty)

    except rosbag.bag.ROSBagUnindexedException:
        print(f"   - Error: Bag file '{bag_path.name}' is unindexed. Please run 'rosbag reindex'.")
        return None
    except Exception as e:
        print(f"   - An unexpected error occurred while processing '{bag_path.name}': {e}")
        return None

    if not timestamps:
        print(f"   - Warning: No synchronized data found in {bag_path.name}.")
        return None

    timestamps = np.array(timestamps)
    # Normalize timestamps to start from zero for cleaner plots
    timestamps -= timestamps[0]

    return {
        "name": bag_path.stem,
        "timestamps": timestamps,
        "errors": np.array(errors),
        "uncertainty": np.array(uncertainties),
    }


def plot_results(data_list: List[Dict[str, Any]], output_path: Path, title: str):
    """Generates and saves a plot for one or more experiment runs."""
    fig, ax = plt.subplots(constrained_layout=True)

    # Use a perceptually uniform color map for clarity
    colors = plt.cm.viridis(np.linspace(0, 1, len(data_list)))

    max_time = 0
    for i, data in enumerate(data_list):
        ts, err, uncert = data["timestamps"], data["errors"], data["uncertainty"]
        if ts[-1] > max_time:
            max_time = ts[-1]

        # Add a prefix to the label only if it's a master plot with multiple runs
        label_prefix = f"{data['name']}: " if len(data_list) > 1 else ""

        ax.plot(
            ts, err,
            label=f"Absolute {label_prefix}Position Error",
            color=colors[i],
            linewidth=2.0
        )
        ax.fill_between(
            ts, err - 3 * uncert, err + 3 * uncert,
            alpha=0.2,
            color=colors[i],
            label=f"{label_prefix}3σ Uncertainty"
        )

    ax.set_title(title, weight='bold')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Position Error (m)')
    ax.set_xlim(0, max_time)
    # ax.set_ylim(bottom=0)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Consolidate legend entries
    handles, labels = ax.get_legend_handles_labels()
    unique_labels = dict(zip(labels, handles))
    ax.legend(unique_labels.values(), unique_labels.keys())

    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Plot saved to '{output_path}'")


def main():
    bag_files_to_process = [
        '../data/bags/ekf_odom_imu.bag',
        '../data/bags/ekf_full.bag',
        '../data/bags/ekf_tests.bag',
    ]

    if not bag_files_to_process:
        print("Error: The list of bag files is empty. Please add paths to the script.")
        return

    # Create a timestamped directory based on the first bag's location
    try:
        first_bag_path = Path(bag_files_to_process[0])
        output_parent_dir = first_bag_path.parent
    except IndexError:
        print("Error: Could not determine a location to save plots.")
        return

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = output_parent_dir.parent / "plots" / f"analysis_plots_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving plots to: {output_dir}\n")

    all_plot_data = []
    for bag_file_str in bag_files_to_process:
        bag_path = Path(bag_file_str)
        if not bag_path.exists():
            print(f"   - Warning: File not found at '{bag_path}'. Skipping.")
            continue

        data = extract_data_from_bag(bag_path)
        if data:
            all_plot_data.append(data)
            # Plot and save an individual graph for this bag
            individual_plot_path = output_dir / f"{data['name']}_error_plot.png"
            plot_results([data], individual_plot_path, f"EKF Error for {data['name']}")

    # Create and save a master plot if multiple valid bags were processed
    if len(all_plot_data) > 1:
        print("\n-> Generating master plot...")
        master_plot_path = output_dir / "master_comparison_plot.png"
        plot_results(all_plot_data, master_plot_path, "Combined EKF Performance Comparison")

    print("\nAnalysis complete. ✨")

if __name__ == '__main__':
    main()