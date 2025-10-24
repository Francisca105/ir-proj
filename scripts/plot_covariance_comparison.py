import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, List
import sys

import matplotlib.pyplot as plt
import numpy as np
import rosbag
import rospkg
import pandas as pd

# Plot config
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

# Other config
SMOOTHING_WINDOW = '10s'

# Time window for zoom in the peak anomaly
TIME_START_SEC = 60.0
TIME_END_SEC = 90.0


def extract_synchronized_data(bag_path: Path) -> Optional[Dict[str, Any]]:
    """
    Extracts and synchronizes EKF estimates and ground truth data from a rosbag
    """
    print(f"-> Processing '{bag_path.name}'...")
    gt_poses = {}
    cov_x, cov_y, cov_yaw = None, None, None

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

    timestamps, errors = [], []
    gt_time_keys = list(gt_poses.keys())

    with rosbag.Bag(bag_path, 'r') as bag:
        for _, msg, _ in bag.read_messages(topics=['/odometry/filtered/global']):
            est_time_key = msg.header.stamp.to_nsec()
            closest_gt_time = min(gt_time_keys, key=lambda k: abs(k - est_time_key))

            if abs(closest_gt_time - est_time_key) < 1e8:
                gt_x, gt_y = gt_poses[closest_gt_time]
                est_pose = msg.pose.pose
                error = np.sqrt((est_pose.position.x - gt_x) ** 2 + (est_pose.position.y - gt_y) ** 2)

                timestamps.append(msg.header.stamp.to_sec())
                errors.append(error)

    if not timestamps:
        print("  - Warning: No synchronized EKF and ground truth data found.")
        return None

    timestamps = np.array(timestamps)
    timestamps -= timestamps[0]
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

def plot_raw_comparison(all_data: List[Dict[str, Any]], output_path: Path, ymax_limit: Optional[float] = None):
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
            linewidth=3.0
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
    print(f"Raw time-series plot saved to '{output_path}'")

def plot_max_error_summary(all_data: List[Dict[str, Any]], output_path: Path):
    print(f"\nGenerating max error summary plot: {output_path.name}...")

    all_data.sort(key=lambda d: d["cov_x"])

    try:
        cov_values = np.array([d['cov_x'] for d in all_data])
        max_errors = np.array([d['max_error'] for d in all_data])

        min_max_error = np.min(max_errors)
        optimum_index = np.argmin(max_errors)
        optimum_cov = cov_values[optimum_index]

    except Exception as e:
        print(f"  - Error: Could not extract summary data. {e}")
        return

    # Create the figure
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    # fig.suptitle("EKF Error Analysis: Maximum Error", fontsize=20, weight='bold')

    colors = plt.cm.viridis(np.linspace(0, 0.9, len(all_data)))

    for i in range(len(cov_values)):
        ax.scatter(cov_values[i], max_errors[i],
                   color=colors[i], s=100,
                   zorder=10, label="_nolegend_")

    ax.plot(optimum_cov, min_max_error, 'g*', markersize=25,  # Increased size to 25
            label=f"Optimum: {optimum_cov:.1E} m²", zorder=20)

    ax.set_xscale('log')
    ax.set_xlabel("Mocap Position Covariance (m²)")
    ax.set_ylabel("Maximum Position Error (m)")
    ax.set_title("Maximum Error vs. Covariance")

    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Max error summary plot saved to '{output_path}'")

def plot_smoothed_comparison(all_data: List[Dict[str, Any]], output_path: Path, ymax_limit: Optional[float] = None):
    print(f"\nGenerating smoothed time-series plot: {output_path.name}...")
    all_data.sort(key=lambda d: d["cov_x"])  # Sort by covariance

    fig, ax = plt.subplots(figsize=(15, 9), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(all_data)))

    for i, data in enumerate(all_data):
        label = f"x: {data['cov_x']:.1E} m²"  # Shorter label

        ts = data["timestamps"]
        err = data["errors"]

        time_mask = (ts >= TIME_START_SEC) & (ts <= TIME_END_SEC)
        ts_sliced = ts[time_mask]
        err_sliced = err[time_mask]

        if len(ts_sliced) == 0:
            continue

        ts_index = pd.to_timedelta(ts_sliced, unit='s')
        err_series = pd.Series(err_sliced, index=ts_index)
        smoothed_err = err_series.rolling(window=SMOOTHING_WINDOW).mean()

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
    print(f"Smoothed time-series plot saved to '{output_path}'")

def main():
    try:
        r = rospkg.RosPack()
        package_path = Path(r.get_path("irobo-project"))
        default_bag_dir = package_path / "data" / "bags" / "mocap_covariance_study"
        default_plot_dir = package_path / "data" / "plots"
    except Exception:
        default_bag_dir = Path.cwd()
        default_plot_dir = Path.cwd()

    parser = argparse.ArgumentParser(description="Analyze EKF performance from multiple rosbags in a directory.")
    parser.add_argument(
        "bag_directory", type=Path, nargs='?', default=default_bag_dir,
        help=f"Directory containing the rosbag files to analyze. (default: {default_bag_dir})"
    )
    parser.add_argument(
        "--out_dir", type=Path, default=default_plot_dir,
        help=f"Directory to save the final plot. (default: {default_plot_dir})"
    )
    parser.add_argument(
        "--ymax", type=float, default=None,
        help="Set a fixed maximum for the y-axis (e.g., --ymax 0.5) for both time-series plots."
    )
    args = parser.parse_args()

    bag_dir: Path = args.bag_directory
    plot_dir: Path = args.out_dir

    if not bag_dir.is_dir():
        print(f"Error: Bag directory not found at '{bag_dir}'")
        sys.exit(1)
    plot_dir.mkdir(parents=True, exist_ok=True)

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

    if all_plot_data:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        ts_raw_filename = f"comparison_raw_timeseries_{timestamp}.png"
        ts_raw_path = plot_dir / ts_raw_filename
        plot_raw_comparison(all_plot_data, ts_raw_path, ymax_limit=args.ymax)

        summary_filename = f"comparison_max_error_{timestamp}.png"
        summary_path = plot_dir / summary_filename
        plot_max_error_summary(all_plot_data, summary_path)

        ts_smoothed_filename = f"comparison_smoothed_timeseries_{timestamp}.png"
        ts_smoothed_path = plot_dir / ts_smoothed_filename
        plot_smoothed_comparison(all_plot_data, ts_smoothed_path, ymax_limit=args.ymax)

        print("\nAnalysis complete.")
    else:
        print("\nNo data was successfully extracted from any bag file. No plot generated.")


if __name__ == '__main__':
    main()