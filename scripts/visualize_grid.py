#!/usr/bin/env python3

"""
Q-Table Visualization Script

This script loads the .pkl files saved by 'q_learning_agent.py',
generates a PNG of the final policy, and an MP4 video of the
policy's evolution over all episodes.

Updates:
- Colors the cell background based on the max Q-value.
- Arrow and text color (black/white) contrasts with the background.
- Q-value text is in the upper-left corner.
- Generates an .mp4 video instead of a .gif.
"""

import os
import sys
import glob
import pickle
import argparse
import shutil
from tqdm import tqdm

# Import visualization libraries
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
import imageio.v2 as imageio  # Use v2 for modern imageio


def get_contrast_color(rgba_color):
    """Calculates luminance and returns black or white for contrast."""
    # RGB values are 0-1
    r, g, b, _ = rgba_color
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return 'black' if luminance > 0.5 else 'white'


def draw_policy(ax, q_table, metadata, episode_num, norm, cmap):
    """Draws the grid, goal, and policy (cells, arrows, text) onto a matplotlib axis."""

    ax.clear()

    # Get grid parameters from metadata
    origin_x = metadata['grid_world_origin_x']
    origin_y = metadata['grid_world_origin_y']
    rows = metadata['grid_rows']
    cols = metadata['grid_cols']
    cell_w = metadata['cell_width']
    cell_h = metadata['cell_height']
    goal_r, goal_c = metadata['goal_state']
    world_w = metadata['grid_world_width']
    world_h = metadata['grid_world_height']

    action_vectors = {
        "north": (0, 0.5 * cell_h),
        "south": (0, -0.5 * cell_h),
        "east": (0.5 * cell_w, 0),
        "west": (-0.5 * cell_w, 0)
    }

    # Draw Goal
    goal_x = origin_x + goal_c * cell_w
    goal_y = origin_y + goal_r * cell_h
    ax.add_patch(patches.Rectangle((goal_x, goal_y), cell_w, cell_h,
                                   facecolor='gold', alpha=1.0, zorder=2))
    ax.text(goal_x + cell_w / 2, goal_y + cell_h / 2, "GOAL",
            horizontalalignment='center', verticalalignment='center',
            fontsize=8, fontweight='bold', zorder=5, color='black')

    # Draw Grid
    for r in range(rows + 1):
        ax.plot([origin_x, origin_x + world_w],
                [origin_y + r * cell_h, origin_y + r * cell_h],
                color='black', lw=0.5, zorder=1)
    for c in range(cols + 1):
        ax.plot([origin_x + c * cell_w, origin_x + c * cell_w],
                [origin_y, origin_y + world_h],
                color='black', lw=0.5, zorder=1)

    # Draw Policy (Cells, Arrows, Q-values)
    for (r, c), actions in q_table.items():
        if (r, c) == (goal_r, goal_c) or not any(actions.values()):
            continue

        best_action = max(actions, key=actions.get)
        max_q = actions[best_action]

        cell_x = origin_x + c * cell_w
        cell_y = origin_y + r * cell_h
        cell_center_x = cell_x + 0.5 * cell_w
        cell_center_y = cell_y + 0.5 * cell_h

        # --- 1. Color the cell background ---
        cell_color_rgba = cmap(norm(max_q))
        ax.add_patch(patches.Rectangle((cell_x, cell_y), cell_w, cell_h,
                                       facecolor=cell_color_rgba, alpha=0.8, zorder=2))

        # --- 2. Get contrast color for text/arrow ---
        contrast_color = get_contrast_color(cell_color_rgba)

        # --- 3. Draw Arrow ---
        dx, dy = action_vectors[best_action]
        ax.arrow(cell_center_x - dx * 0.2, cell_center_y - dy * 0.2,
                 dx, dy,
                 head_width=0.2 * cell_w, color=contrast_color,
                 length_includes_head=True, zorder=3)

        # --- 4. Draw Text (Q-value) in upper-left ---
        text_x = cell_x + 0.05 * cell_w  # 5% padding from left
        text_y = cell_y + 0.95 * cell_h  # 5% padding from top
        ax.text(text_x, text_y, f"{max_q:.0f}",
                horizontalalignment='left', verticalalignment='top',
                fontsize=7, color=contrast_color, zorder=4, fontweight='bold')

    # Set plot limits and labels
    ax.set_xlim(origin_x, origin_x + world_w)
    ax.set_ylim(origin_y, origin_y + world_h)
    ax.set_aspect('equal')
    ax.set_title(f"Q-Learning Policy at Episode {episode_num}", fontsize=12)
    ax.set_xlabel("X (meters)")
    ax.set_ylabel("Y (meters)")
    ax.set_facecolor('#EAEAEA')  # Light gray background for empty cells


def main():
    parser = argparse.ArgumentParser(description="Visualize Q-Learning Policy")
    parser.add_argument("run_directory", type=str,
                        help="Path to the timestamped run directory containing q_table_..._pkl files.")
    args = parser.parse_args()

    run_dir = args.run_directory
    if not os.path.isdir(run_dir):
        print(f"Error: Directory not found: {run_dir}", file=sys.stderr)
        sys.exit(1)

    # 1. Find all episode .pkl files
    search_path = os.path.join(run_dir, "q_table_episode_*.pkl")
    file_list = sorted(glob.glob(search_path),
                       key=lambda f: int(os.path.basename(f).split('_')[-1].split('.')[0]))

    if not file_list:
        print(f"Error: No 'q_table_episode_*.pkl' files found in {run_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(file_list)} Q-table files.")

    # 2. Pre-scan all files to find global Q-value range
    print("Scanning files for global Q-value range...")
    global_min_q = 0.0
    global_max_q = 0.0
    for filepath in tqdm(file_list):
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                q_table = data['q_table']
                if not q_table:
                    continue
                all_q_values = [q for actions in q_table.values() for q in actions.values()]
                if not all_q_values:
                    continue

                local_min = min(all_q_values)
                local_max = max(all_q_values)

                if local_min < global_min_q:
                    global_min_q = local_min
                if local_max > global_max_q:
                    global_max_q = local_max
        except Exception as e:
            print(f"Warning: Could not read {filepath}. Skipping. Error: {e}")

    if global_max_q == 0: global_max_q = 1.0
    if global_min_q == global_max_q: global_min_q = global_max_q - 1.0

    print(f"Global Q-value range: [{global_min_q:.2f}, {global_max_q:.2f}]")

    # Create a diverging colormap (Red -> Yellow -> Green) centered at 0
    try:
        norm = mcolors.TwoSlopeNorm(vmin=global_min_q, vcenter=0, vmax=global_max_q)
    except AttributeError:
        print("Warning: Matplotlib < 3.2. Using simple Normalize. Upgrade matplotlib for better visuals.")
        norm = mcolors.Normalize(vmin=global_min_q, vmax=global_max_q)
    cmap = plt.get_cmap('RdYlGn')

    # 3. Setup plot figure
    with open(file_list[-1], 'rb') as f:
        metadata = pickle.load(f)['metadata']

    fig_width = 8.0
    fig_height = fig_width * (metadata['grid_world_height'] / metadata['grid_world_width']) + 1.0
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # 4. Generate all frames
    frames_dir = os.path.join(run_dir, "temp_frames")
    os.makedirs(frames_dir, exist_ok=True)
    frame_filenames = []

    print("Generating frames for video...")
    for filepath in tqdm(file_list):
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)

            episode_num = int(os.path.basename(filepath).split('_')[-1].split('.')[0])

            draw_policy(ax, data['q_table'], data['metadata'], episode_num, norm, cmap)

            frame_path = os.path.join(frames_dir, f"frame_{episode_num:04d}.png")
            fig.savefig(frame_path, dpi=120, bbox_inches='tight')
            frame_filenames.append(frame_path)

        except Exception as e:
            print(f"Warning: Could not process {filepath}. Skipping. Error: {e}")

    plt.close(fig)

    if not frame_filenames:
        print("Error: No frames were generated. Exiting.", file=sys.stderr)
        shutil.rmtree(frames_dir)
        sys.exit(1)

    # 5. Save final PNG
    final_png_path = os.path.join(run_dir, "policy_final.png")
    shutil.copy(frame_filenames[-1], final_png_path)
    print(f"\nFinal policy image saved to: {final_png_path}")

    # 6. Create Video
    video_path = os.path.join(run_dir, "policy_evolution.mp4")
    print(f"Creating video (this may take a moment)...")

    try:
        with imageio.get_writer(video_path, mode='I', fps=20, codec='libx264', quality=8) as writer:
            for filename in tqdm(frame_filenames):
                image = imageio.imread(filename)
                writer.append_data(image)
        print(f"Policy evolution video saved to: {video_path}")

    except Exception as e:
        print(f"\n--- VIDEO CREATION FAILED ---", file=sys.stderr)
        print(f"Error: {e}", file=sys.stderr)
        print("This often means 'ffmpeg' is not installed or not in your system's PATH.", file=sys.stderr)
        print("Please install ffmpeg or run 'pip install imageio[ffmpeg]' and try again.", file=sys.stderr)

    # 7. Cleanup
    try:
        shutil.rmtree(frames_dir)
        print("Cleaned up temporary frame directory.")
    except Exception as e:
        print(f"Warning: Could not remove temp directory {frames_dir}. Error: {e}")


if __name__ == '__main__':
    main()