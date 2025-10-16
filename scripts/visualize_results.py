#!/usr/bin/env python

"""
visualize_results.py

A script to visualize the results of a Q-learning training session.
It generates two plots:
1. The learned policy overlaid on the map.
2. The learning progress (success rate and a sample Q-value evolution).

How to Run:
- Make sure you have the required libraries: pip install pandas matplotlib opencv-python
- Run this script from your package's 'scripts' directory after training:
  $ python visualize_results.py
"""

import pickle
import pandas as pd
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# --- Configuration ---
MAP_IMAGE_PATH = '/home/nanatsu/catkin_ws/src/rrt_planner/data/lab_map_boxes.pgm'  # IMPORTANT: Update this path
Q_TABLE_PATH = '/home/nanatsu/catkin_ws/src/rrt_planner/results_qlearning/20251016-131451_q_table.pkl'
LOG_PATH = '/home/nanatsu/catkin_ws/src/rrt_planner/results_qlearning/20251016-131451_training_log.csv'
GRID_COLS = 20
GRID_ROWS = 20


def plot_policy_map():
    """Loads the Q-table and draws the learned policy on the map image."""
    try:
        map_image = cv2.imread(MAP_IMAGE_PATH)
        if map_image is None:
            print(f"Error: Could not load map image from {MAP_IMAGE_PATH}")
            return
    except Exception as e:
        print(f"Error loading map image: {e}")
        return

    try:
        with open(Q_TABLE_PATH, 'rb') as f:
            data = pickle.load(f)
            actions = ["forward", "turn_left", "turn_right", "stay"]
            q_table = defaultdict(lambda: {action: 0.0 for action in actions}, data)
    except FileNotFoundError:
        print(f"Error: Q-table file not found at {Q_TABLE_PATH}")
        return

    img_height, img_width, _ = map_image.shape
    cell_pixel_width = img_width / GRID_COLS
    cell_pixel_height = img_height / GRID_ROWS

    # Draw grid lines for clarity
    for i in range(1, GRID_COLS):
        cv2.line(map_image, (int(i * cell_pixel_width), 0), (int(i * cell_pixel_width), img_height), (200, 200, 200), 1)
    for i in range(1, GRID_ROWS):
        cv2.line(map_image, (0, int(i * cell_pixel_height)), (img_width, int(i * cell_pixel_height)), (200, 200, 200),
                 1)

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            state = (r, c)
            if state in q_table and any(q != 0 for q in q_table[state].values()):
                best_action = max(q_table[state], key=q_table[state].get)

                center_x = int((c + 0.5) * cell_pixel_width)
                center_y = int((r + 0.5) * cell_pixel_height)

                if best_action == "stay":
                    cv2.circle(map_image, (center_x, center_y), int(cell_pixel_width / 6), (0, 0, 255), -1)
                else:
                    dx, dy = 0, 0
                    if best_action == "forward":
                        dy = -1
                    elif best_action == "turn_left":
                        dx = -1
                    elif best_action == "turn_right":
                        dx = 1

                    start_point = (center_x, center_y)
                    end_point = (int(center_x + dx * cell_pixel_width / 3), int(center_y + dy * cell_pixel_height / 3))
                    cv2.arrowedLine(map_image, start_point, end_point, (0, 180, 0), 3)

    plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(map_image, cv2.COLOR_BGR2RGB))
    plt.title('Learned Policy Map')
    plt.axis('off')
    plt.savefig('policy_map.png')
    plt.show()


def plot_learning_progress():
    """Loads the training log and plots the success rate and Q-value evolution."""
    try:
        df = pd.read_csv(LOG_PATH)
    except FileNotFoundError:
        print(f"Error: Training log file not found at {LOG_PATH}")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    fig.suptitle('Q-Learning Training Progress', fontsize=16)

    # Subplot 1: Q-value of a sample state
    ax1.plot(df['episode'], df['q_value'], label='Q(s,a) for a sample state')
    ax1.set_ylabel('Q-Value')
    ax1.set_title('Q-Value Evolution for a Specific State-Action')
    ax1.grid(True)
    ax1.legend()

    # Subplot 2: Success Rate (moving average)
    df['success'] = (df['outcome'] == 'goal').astype(int)
    window_size = 50  # Calculate moving average over 50 episodes
    df['success_rate'] = df['success'].rolling(window=window_size, min_periods=1).mean()

    ax2.plot(df['episode'], df['success_rate'], label=f'Success Rate (avg over {window_size} episodes)', color='green')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Success Rate')
    ax2.set_title('Episode Success Rate')
    ax2.grid(True)
    ax2.legend()
    ax2.set_ylim(0, 1)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('learning_progress.png')
    plt.show()


if __name__ == '__main__':
    plot_policy_map()
    plot_learning_progress()