#!/usr/bin/env python3
"""
Analyzes EKF performance from *multiple* rosbags in a directory.

This script processes all bag files in a specified directory,
and generates THREE separate figures:

1. A raw time-series comparison (60s to 90s).
2. A summary scatter plot: Max Position Error vs. Covariance (log scale),
   with the optimum (lowest error) point marked.
3. A smoothed (10s rolling average) time-series comparison (60s to 90s).
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, List
import sys

import matplotlib.pyplot as plt
import numpy as np
import rosbag
import rospkg
import pandas as pd  # For smoothing

# --- Plotting Configuration ---
plt.style.use('seaborn-whitegrid')
plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 18,
    'legend.title_fontsize': 14,
    'legend.fontsize': 12,
    'legend.frameon': True,
    'legend.shadow': True,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# --- Smoothing Configuration ---
SMOOTHING_WINDOW = '10s'  # 10-second rolling average window

# --- Time Window for Time-Series Plots ---
TIME_START_SEC = 60.0
TIME_END_SEC = 90.0


# ----------------------------------------------------------------------------
# --- This function is UNCHANGED from the previous version ---
# ----------------------------------------------------------------------------
def extract_synchronized_data(bag_path: Path) -> Optional[Dict[str, Any]]:
    """
    Extracts and synchronizes EKF estimates and ground truth data from a rosbag.

    Returns:
        A dictionary containing timestamps, errors, covariances, and
        summary statistics (mean and max error).
    """
    print(f"-> Processing '{bag_path.name}'...")
    gt_poses = {}
    cov_x, cov_y, cov_yaw = None, None, None

    try:
        # First pass: cache ground truth
        with rosbag.Bag(bag_path, 'r') as bag:
            for _, msg, _ in bag.read_messages(topics=['/mocap_pose']):
                time_key = msg.header.stamp.to_nsec()
                gt_poses[time_key] = (msg.pose.pose.position.x, msg.pose.pose.position.y)

                if cov_x is None:
                    cov = msg.pose.covariance
                    cov_x, cov_y, cov_yaw = cov[0], cov[7], cov[35]
                    print(f"  - Found covariance: x={cov_x:.1E}, y={cov_y:.1E}, yaw={cov_yaw:.1E}")

        if not gt_poses:
            print("  - Warning: No ground truth messages (/mocap_pose) found.")
            return None

        # Second pass: process EKF messages
        timestamps, errors = [], []
        gt_time_keys = list(gt_poses.keys())

        with rosbag.Bag(bag_path, 'r') as bag:
            for _, msg, _ in bag.read_messages(topics=['/odometry/filtered/global']):
                est_time_key = msg.header.stamp.to_nsec()
                closest_gt_time = min(gt_time_keys, key=lambda k: abs(k - est_time_key))

                if abs(closest_gt_time - est_time_key) < 1e8:  # 100ms tolerance
                    gt_x, gt_y = gt_poses[closest_gt_time]
                    est_pose = msg.pose.pose
                    error = np.sqrt((est_pose.position.x - gt_x) ** 2 + (est_pose.position.y - gt_y) ** 2)

                    timestamps.append(msg.header.stamp.to_sec())
                    errors.append(error)

    except rosbag.bag.ROSBagUnindexedException:
        print(f"  - Error: Bag file '{bag_path.name}' is unindexed. Please run 'rosbag reindex {bag_path}'")
        return None
    except Exception as e:
        print(f"  - An unexpected error occurred: {e}")
        return None

    if not timestamps:
        print("  - Warning: No synchronized EKF and ground truth data found.")
        return None

    timestamps = np.array(timestamps)
    timestamps -= timestamps[0]  # Normalize time
    errors = np.array(errors)

    return {
        "cov_x": cov_x if cov_x is not None else 0.0,
        "cov_y": cov_y if cov_y is not None else 0.0,
        "cov_yaw": cov_yaw if cov_yaw is not None else 0.0,
        "timestamps": timestamps,
        "errors": errors,
        "mean_error": np.mean(errors),
        "max_error": np.max(errors),
    }


# ----------------------------------------------------------------------------
# --- PLOT 1: Raw Time Series (Thin Lines, 60-90s) ---
# ----------------------------------------------------------------------------
def plot_raw_comparison(all_data: List[Dict[str, Any]], output_path: Path, ymax_limit: Optional[float] = None):
    """
    Generates the time-series comparison plot with raw lines (60-90s).
    """
    print(f"\nGenerating raw time-series plot: {output_path.name}...")
    all_data.sort(key=lambda d: d["cov_x"])  # Sort by covariance

    fig, ax = plt.subplots(figsize=(15, 9), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(all_data)))

    for i, data in enumerate(all_data):
        label = (
            f"x: {data['cov_x']:.1E} m², "
            f"y: {data['cov_y']:.1E} m², "
            f"yaw: {data['cov_yaw']:.1E} rad²"
        )

        # --- Slice data to the 60-90s window ---
        ts = data["timestamps"]
        err = data["errors"]
        time_mask = (ts >= TIME_START_SEC) & (ts <= TIME_END_SEC)
        ts_sliced = ts[time_mask]
        err_sliced = err[time_mask]

        if len(ts_sliced) == 0:
            print(f"  - Warning: No data found between {TIME_START_SEC}s and {TIME_END_SEC}s for {label}")
            continue

        ax.plot(
            ts_sliced,
            err_sliced,
            label=label,
            color=colors[i],
            linewidth=3.0  # Thin lines
        )

    ax.set_title(f"Error values near the MoCap failure peak ({TIME_START_SEC}s - {TIME_END_SEC}s)", weight='bold')
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Absolute Position Error (m)")

    ax.set_xlim(TIME_START_SEC, TIME_END_SEC)

    if ymax_limit is not None:
        ax.set_ylim(0, ymax_limit)
    else:
        ax.set_ylim(bottom=0)

    ax.legend(title="Mocap Input Covariance", loc="upper left")
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Raw time-series plot saved to '{output_path}'")


# ----------------------------------------------------------------------------
# --- PLOT 2: Summary (Max Error) ---
# ----------------------------------------------------------------------------
def plot_max_error_summary(all_data: List[Dict[str, Any]], output_path: Path):
    """
    Generates a scatter plot of Max Error vs Covariance (log scale).
    """
    print(f"\nGenerating max error summary plot: {output_path.name}...")

    all_data.sort(key=lambda d: d["cov_x"])  # Sort by covariance values for consistent color mapping

    try:
        cov_values = np.array([d['cov_x'] for d in all_data])
        max_errors = np.array([d['max_error'] for d in all_data])

        # --- Find Optimum (Lowest Max Error) ---
        min_max_error = np.min(max_errors)
        optimum_index = np.argmin(max_errors)
        optimum_cov = cov_values[optimum_index]

    except Exception as e:
        print(f"  - Error: Could not extract summary data. {e}")
        return

    # Create the figure
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    # fig.suptitle("EKF Error Analysis: Maximum Error", fontsize=20, weight='bold')  # Updated title

    # Generate colors from the same colormap
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(all_data)))

    # Scatter plot with consistent colors and larger size
    # We plot each point individually to assign a color from the colormap
    for i in range(len(cov_values)):
        ax.scatter(cov_values[i], max_errors[i],
                   color=colors[i], s=100,  # Increased size to 100
                   zorder=10, label="_nolegend_")
        # Label for legend, only for the first point (or you can create a custom legend)

    # Plot optimum with a larger star and a distinct, consistent color (e.g., green for optimum)
    ax.plot(optimum_cov, min_max_error, 'g*', markersize=25,  # Increased size to 25
            label=f"Optimum: {optimum_cov:.1E} m²", zorder=20)

    ax.set_xscale('log')
    ax.set_xlabel("Mocap Position Covariance (m²)")
    ax.set_ylabel("Maximum Position Error (m)")
    ax.set_title("Maximum Error vs. Covariance")

    # Custom legend: for the scatter points we add an entry that references the color scheme
    # and the optimum point is already labeled.
    # A simpler approach for the scatter points: just indicate the general trend.
    # The current approach (labeling first point) is fine but can get crowded.
    # Let's simplify the legend for scatter points.
    handles, labels = ax.get_legend_handles_labels()
    # Filter out _nolegend_ labels
    filtered_handles = [h for h, l in zip(handles, labels) if l != "_nolegend_"]
    filtered_labels = [l for h, l in zip(handles, labels) if l != "_nolegend_"]

    # Re-add a general label for the data points if desired, or rely on the optimum label
    if len(all_data) > 0:
        # Instead of individual labels for each point, let's just add one for "Data Points"
        # and remove the individual scatter point labels.
        # This requires slightly re-thinking how labels are generated initially for `scatter`
        # For simplicity, we can just add a single placeholder handle for 'Data Points'
        # if the individual scatter point labels become too noisy.
        pass  # The loop generates individual labels now, let's keep it for now.

    # ax.legend(title="Legend", loc="upper right")  # Adjusted legend for clarity
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Max error summary plot saved to '{output_path}'")

# ----------------------------------------------------------------------------
# --- PLOT 3: Smoothed Time Series (60-90s) ---
# ----------------------------------------------------------------------------
def plot_smoothed_comparison(all_data: List[Dict[str, Any]], output_path: Path, ymax_limit: Optional[float] = None):
    """
    Generates the time-series comparison plot with smoothed lines (60-90s).
    """
    print(f"\nGenerating smoothed time-series plot: {output_path.name}...")
    all_data.sort(key=lambda d: d["cov_x"])  # Sort by covariance

    fig, ax = plt.subplots(figsize=(15, 9), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(all_data)))

    for i, data in enumerate(all_data):
        label = f"x: {data['cov_x']:.1E} m²"  # Shorter label

        ts = data["timestamps"]
        err = data["errors"]

        # --- Slice data to the 60-90s window BEFORE smoothing ---
        time_mask = (ts >= TIME_START_SEC) & (ts <= TIME_END_SEC)
        ts_sliced = ts[time_mask]
        err_sliced = err[time_mask]

        if len(ts_sliced) == 0:
            # Skip this run if no data in window
            continue

        # Smooth data using pandas
        try:
            ts_index = pd.to_timedelta(ts_sliced, unit='s')
            err_series = pd.Series(err_sliced, index=ts_index)
            smoothed_err = err_series.rolling(window=SMOOTHING_WINDOW).mean()
        except Exception as e:
            print(f"  - Warning: Could not smooth data for {label}. Plotting raw. Error: {e}")
            smoothed_err = err_sliced  # Fallback

        ax.plot(
            ts_sliced,
            smoothed_err,
            label=label,
            color=colors[i],
            linewidth=2.5
        )

    ax.set_title(f"Smoothed Position Error ({SMOOTHING_WINDOW} Avg, {TIME_START_SEC}s - {TIME_END_SEC}s)",
                 weight='bold')
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Absolute Position Error (m)")

    ax.set_xlim(TIME_START_SEC, TIME_END_SEC)

    if ymax_limit is not None:
        ax.set_ylim(0, ymax_limit)
    else:
        ax.set_ylim(bottom=0)

    ax.legend(title="Mocap Cov (x)", loc="upper left", fontsize=10)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Smoothed time-series plot saved to '{output_path}'")


# ----------------------------------------------------------------------------
# --- Main Function ---
# ----------------------------------------------------------------------------
def main():
    """
    Main execution function.
    """
    # --- Find default directories ---
    try:
        r = rospkg.RosPack()
        package_path = Path(r.get_path("irobo-project"))
        default_bag_dir = package_path / "data" / "bags" / "mocap_covariance_study"
        default_plot_dir = package_path / "data" / "plots"
    except Exception:
        default_bag_dir = Path.cwd()
        default_plot_dir = Path.cwd()

    # --- Argument Parsing ---
    parser = argparse.ArgumentParser(description="Analyze EKF performance from multiple rosbags in a directory.")
    parser.add_argument(
        "bag_directory", type=Path, nargs='?', default=default_bag_dir,
        help=f"Directory containing the rosbag files to analyze. (default: {default_bag_dir})"
    )
    # --- THIS LINE WAS CORRECTED ---
    parser.add_argument(
        "--out_dir", type=Path, default=default_plot_dir,
        help=f"Directory to save the final plot. (default: {default_plot_dir})"
    )
    # --- END CORRECTION ---
    parser.add_argument(
        "--ymax", type=float, default=None,
        help="Set a fixed maximum for the y-axis (e.g., --ymax 0.5) for both time-series plots."
    )
    args = parser.parse_args()

    # --- Path Validation ---
    bag_dir: Path = args.bag_directory
    plot_dir: Path = args.out_dir

    if not bag_dir.is_dir():
        print(f"Error: Bag directory not found at '{bag_dir}'")
        sys.exit(1)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # --- Data Extraction ---
    bag_files = sorted(list(bag_dir.glob("*.bag")))
    if not bag_files:
        print(f"Error: No .bag files found in '{bag_dir}'")
        sys.exit(1)

    print(f"Found {len(bag_files)} bag files to process...")

    all_plot_data = []
    for bag_path in bag_files:
        plot_data = extract_synchronized_data(bag_path)
        if plot_data:
            all_plot_data.append(plot_data)

    # --- Plotting ---
    if all_plot_data:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # --- Generate Plot 1: Raw Time-Series ---
        ts_raw_filename = f"comparison_raw_timeseries_{timestamp}.png"
        ts_raw_path = plot_dir / ts_raw_filename
        plot_raw_comparison(all_plot_data, ts_raw_path, ymax_limit=args.ymax)

        # --- Generate Plot 2: Max Error Summary ---
        summary_filename = f"comparison_max_error_{timestamp}.png"
        summary_path = plot_dir / summary_filename
        plot_max_error_summary(all_plot_data, summary_path)

        # --- Generate Plot 3: Smoothed Time-Series ---
        ts_smoothed_filename = f"comparison_smoothed_timeseries_{timestamp}.png"
        ts_smoothed_path = plot_dir / ts_smoothed_filename
        plot_smoothed_comparison(all_plot_data, ts_smoothed_path, ymax_limit=args.ymax)

        print("\nAnalysis complete. ✨")
    else:
        print("\nNo data was successfully extracted from any bag file. No plot generated.")


if __name__ == '__main__':
    main()