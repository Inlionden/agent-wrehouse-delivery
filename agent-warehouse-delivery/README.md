# Two-Agent Warehouse Delivery RL

A reinforcement learning project implementing Deep Q-Networks (DQN) for a two-agent warehouse delivery system. Each agent learns to efficiently pick up orders from a warehouse and deliver them to designated locations.

## Features

- **Two Independent Agents**: Each agent has its own DQN network and learns independently
- **Early Stopping**: Automatic training termination when performance plateaus
- **Model Checkpointing**: Saves both best and latest model checkpoints
- **Training Modes**:
  - **Fast Training**: High-speed training without visualization
  - **Visual Training**: Watch agents learn in real-time with live rendering
- **Reward Visualization**: Automatic generation of training statistics plots
- **Training Logs**: CSV logging of all training metrics

## Project Structure

```
agent-warehouse-delivery/
│
├── assets/
│   └── screenshots/
│       ├── gameplay.png
│       └── training_stats.png
│
├── models/
│   ├── agent0/
│   │   ├── agent0_latest.pth
│   │   └── agent0_best.pth
│   │
│   └── agent1/
│       ├── agent1_latest.pth
│       └── agent1_best.pth
│
├── src/
│   ├── env/
│   │   ├── __init__.py
│   │   ├── warehouse_env.py
│   │   └── order.py
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── dqn.py
│   │   ├── replay_buffer.py
│   │   └── dqn_agent.py
│   │
│   ├── train.py
│   ├── play.py
│   ├── config.py
│   └── __main__.py
│
├── logs/
│   └── training_log.csv
│
├── requirements.txt
├── .gitignore
├── README.md
├── LICENSE
└── main.py
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd agent-warehouse-delivery
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Main Program

```bash
python main.py
```

Or directly:
```bash
python -m src
```

### Training Modes

#### 1. Fast Training Mode
High-speed training without visualization. Best for long training runs.
- No rendering overhead
- Faster episode execution
- Progress shown in terminal

#### 2. Visual Training Mode
Watch agents learn in real-time with live rendering.
- Live visualization of agent behavior
- Slower FPS for better observation
- Controls:
  - `Q`: Quit training
  - `S`: Switch to fast training mode
  - `P`: Pause/Resume training

#### 3. Play Mode
Watch trained agents perform (no training).
- Uses best saved models
- Controls:
  - `Q`: Quit
  - `R`: Restart episode

## Configuration

All hyperparameters and settings can be modified in `src/config.py`:

- **RL Hyperparameters**: Learning rate, gamma, epsilon decay, etc.
- **Environment Settings**: Grid size, max orders, spawn rate
- **Training Settings**: Batch size, memory size, save intervals
- **Early Stopping**: Patience and minimum improvement threshold

## Model Files

- **Best Models**: `models/agent0/agent0_best.pth` and `models/agent1/agent1_best.pth`
  - Saved when performance improves
  - Used in play mode
  
- **Latest Models**: `models/agent0/agent0_latest.pth` and `models/agent1/agent1_latest.pth`
  - Saved periodically during training
  - Used to resume training

## Training Outputs

- **Training Stats Plot**: `assets/screenshots/training_stats.png`
  - Shows deliveries and rewards over episodes
  - Updated periodically during training

- **Training Log**: `logs/training_log.csv`
  - CSV file with episode-by-episode metrics
  - Columns: episode, deliveries, total_reward, epsilon

## Environment Details

- **Grid Size**: 7x7
- **Actions**: 6 actions per agent (Up, Down, Left, Right, Pickup, Deliver)
- **State Space**: 18-dimensional vector per agent
- **Rewards**:
  - +20 for successful delivery
  - +3 for picking up order
  - -0.02 per step (encourages efficiency)
  - Penalties for invalid actions

## Early Stopping

Training automatically stops if:
- No improvement in 50-episode moving average for `EARLY_STOP_PATIENCE` episodes (default: 200)
- Minimum improvement threshold: `EARLY_STOP_MIN_DELTA` (default: 0.1)

## License

See LICENSE file for details.

## Notes

- Old files `f8.py` and `f9.py` are kept for reference but ignored by git
- Models are saved in PyTorch format (.pth)
- Training can be interrupted with Ctrl+C and will save latest models
