# How to Run the Project

## Prerequisites

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   Required packages:
   - torch >= 2.0.0
   - numpy >= 1.24.0
   - pygame >= 2.5.0
   - matplotlib >= 3.7.0

## Running the Project

### Method 1: Using main.py (Recommended)
```bash
cd agent-warehouse-delivery
python main.py
```

### Method 2: Using Python module syntax
```bash
cd agent-warehouse-delivery
python -m src
```

## Menu Options

When you run the program, you'll see a menu:

```
======================================================================
2-AGENT WAREHOUSE DELIVERY (SEPARATE NETWORKS)
======================================================================

1. Fast Training Mode (No visualization)
2. Visual Training Mode (See training live)
3. Play Mode (Watch trained agents)
4. Exit

Enter choice (1-4):
```

### Option 1: Fast Training Mode
- High-speed training without visualization
- Best for long training runs
- Progress shown in terminal
- Example: Enter `1`, then `3000` for episodes

### Option 2: Visual Training Mode
- Watch agents learn in real-time
- Live rendering of the warehouse environment
- Controls:
  - **Q**: Quit training
  - **S**: Switch to fast training mode
  - **P**: Pause/Resume training
- Example: Enter `2`, then `100` for episodes

### Option 3: Play Mode
- Watch trained agents perform (no training)
- Uses best saved models
- Controls:
  - **Q**: Quit
  - **R**: Restart episode

## Quick Start Example

```bash
# 1. Navigate to project directory
cd agent-warehouse-delivery

# 2. Install dependencies (if not already installed)
pip install -r requirements.txt

# 3. Run the program
python main.py

# 4. Choose option 1 for fast training
# 5. Enter number of episodes (e.g., 100)
```

## Troubleshooting

### Import Errors
If you get import errors, make sure you're running from the `agent-warehouse-delivery` directory:
```bash
cd D:\ganesha\Om\rl_proj\agent-warehouse-delivery
python main.py
```

### Module Not Found
If you see "ModuleNotFoundError", ensure you're in the correct directory and dependencies are installed:
```bash
pip install -r requirements.txt
```

### Pygame Display Issues
If pygame window doesn't appear:
- Make sure you have a display available (for visual training/play modes)
- On Windows, this should work automatically
- Fast training mode doesn't require a display

## Output Files

After training, you'll find:
- **Models**: `models/agent0/` and `models/agent1/`
- **Training Stats**: `assets/screenshots/training_stats.png`
- **Training Log**: `logs/training_log.csv`
