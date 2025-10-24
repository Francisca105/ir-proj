import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import rosbag

plt.style.use('seaborn-whitegrid')
plt.rcParams.update({
    'figure.figsize': (12, 7),
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 12,
})


def extract_synchronized_data(bag_path: Path) -> Optional[Dict[str, Any]]:
    print(f"-> Processing '{bag_path.name}'...")
    gt_poses = {}
    try:
        with rosbag.Bag(bag_path, 'r') as bag:
            for _, msg, _ in bag.read_messages(topics=['/mocap_pose']):
                time_key = msg.header.stamp.to_nsec()
                gt_poses[time_key] = (msg.pose.pose.position.x, msg.pose.pose.position.y)

        if not gt_poses:
            print("   - Warning: No ground truth messages (/mocap_pose) found.")
            return None

        timestamps, errors, uncertainties = [], [], []
        gt_time_keys = list(gt_poses.keys())

        with rosbag.Bag(bag_path, 'r') as bag:
            for _, msg, _ in bag.read_messages(topics=['/odometry/filtered/global']):
                est_time_key = msg.header.stamp.to_nsec()

                closest_gt_time = min(gt_time_keys, key=lambda k: abs(k - est_time_key))

                if abs(closest_gt_time - est_time_key) < 1e8:
                    gt_x, gt_y = gt_poses[closest_gt_time]
                    est_pose = msg.pose.pose

                    error = np.sqrt((est_pose.position.x - gt_x) ** 2 + (est_pose.position.y - gt_y) ** 2)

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

    timestamps = np.array(timestamps)
    timestamps -= timestamps[0]

    return {
        "name": bag_path.stem,
        "timestamps": timestamps,
        "errors": np.array(errors),
        "uncertainty": np.array(uncertainties),
    }


def plot_error_with_uncertainty(data: Dict[str, Any], output_path: Path, ymax_limit: Optional[float] = None):
    fig, ax = plt.subplots(constrained_layout=True)

    ts = data["timestamps"]
    err = data["errors"]
    uncert = data["uncertainty"]  # This is 1-sigma

    ax.fill_between(
        ts,
        0,
        uncert,
        alpha=0.3,
        color="#D55E00",
        label="1σ Uncertainty Bound"
    )

    ax.plot(ts, err, label="Absolute Position Error", color="#0072B2", linewidth=2.0)

    #ax.set_title(f"EKF Position Error Analysis: {data['name']}", weight='bold')
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (m)")
    ax.set_xlim(0, ts[-1])
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    if ymax_limit is not None:
        ax.set_ylim(0, ymax_limit)

    ax.legend()

    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved to '{output_path}'")


def main():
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

    plot_data = extract_synchronized_data(bag_path)

    if plot_data:
        script_dir = Path(__file__).resolve().parent
        output_dir = script_dir / "../data/plots"
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{plot_data['name']}_error_plot_{timestamp}.png"
        output_path = output_dir / output_filename

        plot_error_with_uncertainty(plot_data, output_path, ymax_limit=args.ymax)
        print("\nAnalysis complete. ✨")


if __name__ == '__main__':
    main()