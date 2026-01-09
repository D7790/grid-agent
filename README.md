# Grid Agent - DQN Bot for Mines Game

A Deep Q-Network (DQN) reinforcement learning agent that plays a mines-style grid game using browser automation.

## Overview

This project trains a DQN agent on gameplay data and deploys it to play a 5x5 grid-based mines game via Selenium browser automation.

## Features

- **DQN Training:** Train a neural network on collected gameplay data
- **Browser Automation:** Deploy the trained agent to play in real-time
- **Data Collection:** Collect gameplay data for training

## Project Structure

```
grid_agent/
├── README.md
├── requirements.txt
│
├── training/
│   ├── train_dqn.py              # DQN training script
│   ├── prepare_dataset.py        # Dataset preparation
│   └── analyze_training_data.py  # Data analysis
│
├── data_collection/
│   ├── collect_data_fixed.py     # Gameplay data collector
│   ├── ultra_fast_collector.py   # Fast data collector
│   └── separate_winning_data.py  # Filter winning games
│
├── deployment/
│   ├── deploy_bot.py             # Deploy trained agent
│   └── stake.py                  # Main game interface
│
├── models/                       # Download from Hugging Face
│   └── best_model.pth            # Best trained DQN model
│
└── game/
    ├── LearnableMinesGame.py     # Game environment
    ├── env_and_dqn.py            # Environment and DQN classes
    └── web_game.html             # Web game interface
```

## 🤗 Model Weights

Models are hosted on Hugging Face Hub:

**Download:** [https://huggingface.co/YOUR_USERNAME/grid-agent](https://huggingface.co/YOUR_USERNAME/grid-agent)

| Model | Size | Description |
|-------|------|-------------|
| `best_model.pth` | 318 KB | Best performing DQN checkpoint |

## How It Works

### 1. Data Collection
Collect gameplay data using the browser automation scripts:
```python
python data_collection/collect_data_fixed.py
```

### 2. Training
Train the DQN model on collected data:
```python
python training/train_dqn.py
```

### 3. Deployment
Deploy the trained agent to play:
```python
python deployment/deploy_bot.py
```

## Model Architecture

```
DQN Network:
├── Input: 25 (5x5 grid state)
├── Hidden Layer 1: 256 neurons (ReLU)
├── Hidden Layer 2: 256 neurons (ReLU)
└── Output: 25 (action probabilities for each tile)
```

## Training Configuration

- **Batch Size:** 2048
- **Epochs:** 36
- **Learning Rate:** 5e-5 (with scheduler)
- **Gamma:** 0.99
- **Optimizer:** Adam
- **Early Stopping:** 15 epochs patience

## Requirements

```
torch
numpy
pandas
selenium
matplotlib
```

## Setup

1. Install dependencies:
```bash
pip install torch numpy pandas selenium matplotlib
```

2. Download ChromeDriver matching your Chrome version
3. Download model from Hugging Face to `models/` folder
4. Run the deployment script

## Author

Created: October 2025

---

*A reinforcement learning project exploring DQN agents for grid-based decision making.*
