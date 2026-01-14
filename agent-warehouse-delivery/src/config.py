"""
Configuration file for Two-Agent Warehouse Delivery RL project
"""
import os

# Grid and Display Configuration
GRID_SIZE = 7
CELL_SIZE = 80
WINDOW_WIDTH = GRID_SIZE * CELL_SIZE
WINDOW_HEIGHT = GRID_SIZE * CELL_SIZE + 120
FPS = 5
VISUAL_TRAINING_FPS = 10  # Slower FPS for visual training mode

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (0, 100, 255)
YELLOW = (255, 255, 0)
PURPLE = (128, 0, 255)
ORANGE = (255, 140, 0)
CYAN = (0, 255, 255)
GRAY = (100, 100, 100)
DARK_GREEN = (0, 128, 0)
PINK = (255, 105, 180)

# Game settings
MAX_CARRY_PER_AGENT = 2
MAX_ACTIVE_ORDERS = 4
ORDER_SPAWN_RATE = 0.15

# RL Hyperparameters
LEARNING_RATE = 0.0005
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.996
BATCH_SIZE = 128
MEMORY_SIZE = 50000
TARGET_UPDATE = 20
SAVE_INTERVAL = 100

# Early stopping parameters
EARLY_STOP_PATIENCE = 200  # Stop if no improvement for this many episodes
EARLY_STOP_MIN_DELTA = 0.1  # Minimum improvement to reset patience

# Model paths
MODEL_DIR_A0 = "models/agent0"
MODEL_DIR_A1 = "models/agent1"
MODEL_PATH_A0_BEST = os.path.join(MODEL_DIR_A0, "agent0_best.pth")
MODEL_PATH_A0_LATEST = os.path.join(MODEL_DIR_A0, "agent0_latest.pth")
MODEL_PATH_A1_BEST = os.path.join(MODEL_DIR_A1, "agent1_best.pth")
MODEL_PATH_A1_LATEST = os.path.join(MODEL_DIR_A1, "agent1_latest.pth")

# Asset paths
REWARD_PLOT_PATH = "assets/screenshots/training_stats.png"
GAMEPLAY_SCREENSHOT_PATH = "assets/screenshots/gameplay.png"
TRAINING_LOG_PATH = "logs/training_log.csv"

# Create directories
os.makedirs(MODEL_DIR_A0, exist_ok=True)
os.makedirs(MODEL_DIR_A1, exist_ok=True)
os.makedirs("assets/screenshots", exist_ok=True)
os.makedirs("logs", exist_ok=True)
