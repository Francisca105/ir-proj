#!/usr/bin/env python3

"""
A simple script to visualize Q-learning results using Matplotlib.
It can plot:
  1. The training log (.csv file)
  2. The policy and value function (.pkl file)
"""

import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt
import argparse
import sys
import os
from collections import defaultdict

# --- IMPORTANT ---
# These dimensions MUST match the grid settings in your ROS script.
GRID_ROWS = 8
GRID_COLS = 10
ACTIONS = ["forward", "turn_left", "turn_right"]


def plot_training_log(log_path):
    """
    Plots the total reward per episode with a rolling mean.
    """
    try:
        df = pd.read_csv(log_path)
    except FileNotFoundError:
        print(f"Error: Log file not found at {log_path}")
        return

    if 'episode' not in df.columns or 'total_reward' not in df.columns:
        print("Error: Log file missing 'episode' or 'total_reward' columns.")
        return

    # Calculate a rolling average to see the trend
    window_size = 20  # You can adjust this
    df['reward_rolling_mean'] = df['total_reward'].rolling(window=window_size).mean()

    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 7))

    # --- FIX IS HERE ---
    # Convert pandas Series to numpy arrays using .to_numpy()
    ax.plot(df['episode'].to_numpy(), df['total_reward'].to_numpy(), 'b-', alpha=0.3, label='Total Reward (Raw)')

    # --- AND FIX IS HERE ---
    ax.plot(df['episode'].to_numpy(), df['reward_rolling_mean'].to_numpy(), 'r-', linewidth=2, label=f'Rolling Mean (window={window_size})')

    ax.set_title('Training Progress: Total Reward per Episode')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.7)

    print(f"Displaying training log plot for {log_path}...")
    plt.tight_layout()
    plt.show()


def plot_policy(q_table_path):
    """
    Plots the learned value function (V(s)) as a heatmap and
    the policy (best action) as text annotations.
    """
    try:
        with open(q_table_path, 'rb') as f:
            # Re-wrap in a defaultdict just like the agent's
            q_table_data = pickle.load(f)
            q_table = defaultdict(lambda: {a: 0.0 for a in ACTIONS}, q_table_data)

    except FileNotFoundError:
        print(f"Error: Q-table file not found at {q_table_path}")
        return
    except Exception as e:
        print(f"Error loading pickle file: {e}")
        return

    # Create grids to store the value function and policy
    # V(s) = max_a Q(s, a)
    value_grid = np.zeros((GRID_ROWS, GRID_COLS))
    policy_grid = np.full((GRID_ROWS, GRID_COLS), "", dtype=object)

    # Simple action characters for the plot
    action_symbols = {
        "forward": "F",
        "turn_left": "L",
        "turn_right": "R",
    }

    # Populate the grids
    for state, actions in q_table.items():
        if not any(actions.values()):  # Skip empty/all-zero entries
            continue

        row, col = state
        if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
            best_action = max(actions, key=actions.get)
            best_value = actions[best_action]

            value_grid[row, col] = best_value
            policy_grid[row, col] = action_symbols.get(best_action, "?")

    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot the value function as a heatmap
    # We use origin='lower' because row 0 is at the bottom (y_origin)
    im = ax.imshow(value_grid, cmap='viridis', origin='lower', interpolation='nearest')

    # Add a colorbar to show the Q-value scale
    cbar = fig.colorbar(im, ax=ax, label='Max Q-Value (V(s))')

    # Get min/max values for text color threshold
    vmin = value_grid.min()
    vmax = value_grid.max()
    threshold = (vmax + vmin) / 2.0

    # Add the policy (best action) as text on top
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            text = policy_grid[r, c]
            if text:
                # Use white text for dark cells, black text for light cells
                text_color = "w" if value_grid[r, c] < threshold else "k"
                ax.text(c, r, text, ha='center', va='center', color=text_color, fontsize=10, fontweight='bold')

    ax.set_title(f'Policy and Value Function\n(from {os.path.basename(q_table_path)})')
    ax.set_xlabel('Grid Column')
    ax.set_ylabel('Grid Row')

    # Set up grid ticks
    ax.set_xticks(np.arange(GRID_COLS))
    ax.set_yticks(np.arange(GRID_ROWS))
    ax.set_xticklabels(np.arange(GRID_COLS))
    ax.set_yticklabels(np.arange(GRID_ROWS))

    # Add minor grid lines to show cells
    ax.set_xticks(np.arange(GRID_COLS + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(GRID_ROWS + 1) - 0.5, minor=True)
    ax.grid(which='minor', color='w', linestyle='-', linewidth=1, alpha=0.3)
    ax.tick_params(which='minor', size=0)

    print(f"Displaying policy/value plot for {q_table_path}...")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(
        description="Visualize Q-learning log (.csv) or policy (.pkl) files.",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        'file_path',
        type=str,
        help="Path to the .csv (log) or .pkl (Q-table) file to visualize."
    )

    # Check if we got any arguments
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()

    # Check file extension to decide which plot to make
    file_path = args.file_path

    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        sys.exit(1)

    if file_path.endswith('.csv'):
        plot_training_log(file_path)
    elif file_path.endswith('.pkl'):
        plot_policy(file_path)
    else:
        print("Error: Invalid file type.")
        print("Please provide a path to a .csv (log) or .pkl (Q-table) file.")
        sys.exit(1)