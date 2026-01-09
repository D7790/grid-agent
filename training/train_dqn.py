import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import os
import matplotlib.pyplot as plt
import sys

# ==============================
# ⚙️ DEVICE CONFIGURATION
# ==============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🧠 Using device: {device}")

# ==============================
# 📄 LOAD DATA
# ==============================

df = pd.read_pickle("winning_data.pkl")
print("📄 Converting DataFrame to list of transitions...")

if "next_state" not in df.columns:
    raise KeyError("❌ Missing 'next_state' column in dataset. Please ensure it's recorded correctly.")

def safe_parse(x):
    if isinstance(x, str):
        return eval(x)
    return x  # already a list or array

states = np.vstack(df["state"].apply(safe_parse).values)
actions = df["action"].values
rewards = df["reward"].values
next_states = np.vstack(df["next_state"].apply(safe_parse).values)
dones = df["done"].astype(bool).values

# ✅ Normalize rewards for stability
rewards = rewards / (np.max(np.abs(rewards)) + 1e-8)

print(f"📦 Loaded {len(df)} samples for training.")

# ==============================
# 🧠 DQN MODEL
# ==============================

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

state_dim = states.shape[1]
action_dim = len(np.unique(actions))

model = DQN(state_dim, action_dim).to(device)
target_model = DQN(state_dim, action_dim).to(device)
target_model.load_state_dict(model.state_dict())

# ==============================
# ⚙️ TRAINING CONFIG
# ==============================

BATCH_SIZE = 2048
EPOCHS = 36
LEARNING_RATE = 5e-5  # 🔧 Reduced from 1e-4
GAMMA = 0.99
TARGET_UPDATE = 10  # 🔧 Changed from 5 to 10 for stability
TAU = 0.005  # 🔧 Soft update parameter (NEW!)
MAX_GRAD_NORM = 1.0  # 🔧 Increased clipping threshold
PATIENCE = 15  # 🔧 Early stopping patience
SAVE_DIR = "checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)  # 🔧 Learning rate scheduler
criterion = nn.MSELoss()
scaler = torch.amp.GradScaler('cuda')  # Mixed precision

# ==============================
# 🧩 DATALOADER
# ==============================

dataset = TensorDataset(
    torch.tensor(states, dtype=torch.float32),
    torch.tensor(actions, dtype=torch.int64),
    torch.tensor(rewards, dtype=torch.float32),
    torch.tensor(next_states, dtype=torch.float32),
    torch.tensor(dones, dtype=torch.float32),
)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ==============================
# 🚀 TRAIN LOOP
# ==============================

losses = []
epsilon = 1.0
running_loss = 0
best_loss = float('inf')
patience_counter = 0

for epoch in range(EPOCHS):
    epoch_loss = 0
    for batch in dataloader:
        state, action, reward, next_state, done = [b.to(device) for b in batch]

        with torch.amp.autocast('cuda'):
            q_values = model(state).gather(1, action.unsqueeze(1)).squeeze(1)
            next_q_values = target_model(next_state).max(1)[0]
            expected_q_values = reward + GAMMA * next_q_values * (1 - done)
            loss = criterion(q_values, expected_q_values.detach())

        # 🛑 Skip if loss explodes
        if torch.isnan(loss):
            print("⚠️ NaN detected in loss — skipping this batch.")
            continue

        optimizer.zero_grad()
        scaler.scale(loss).backward()

        # ✅ Gradient Clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_GRAD_NORM)

        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(dataloader)
    running_loss = 0.9 * running_loss + 0.1 * avg_loss  # smoothed tracking
    losses.append(avg_loss)
    epsilon = max(0.99 - 0.0005 * epoch, 0.01)

    print(f"Epoch [{epoch+1}/{EPOCHS}] | Avg Loss: {avg_loss:.6f} | Smoothed: {running_loss:.6f} | Epsilon: {epsilon:.4f}")

    # 🔧 Learning rate scheduling
    scheduler.step(avg_loss)
    
    # 🔧 SOFT UPDATE target network every epoch (smoother than hard update)
    for target_param, param in zip(target_model.parameters(), model.parameters()):
        target_param.data.copy_(TAU * param.data + (1.0 - TAU) * target_param.data)
    
    # 🔧 Early stopping
    if avg_loss < best_loss:
        best_loss = avg_loss
        patience_counter = 0
        torch.save(model.state_dict(), f"{SAVE_DIR}/best_model.pth")
        print(f"   💎 New best model saved! Loss: {best_loss:.6f}")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"\n⚠️ Early stopping triggered! No improvement for {PATIENCE} epochs.")
            print(f"   Best loss was: {best_loss:.6f}")
            break

    if (epoch + 1) % TARGET_UPDATE == 0:
        torch.save(model.state_dict(), f"{SAVE_DIR}/dqn_epoch_{epoch+1}.pth")
        print(f"💾 Checkpoint saved: {SAVE_DIR}/dqn_epoch_{epoch+1}.pth")

torch.save(model.state_dict(), "final_dqn_model_5.pth")
print("🎯 Training complete! Model saved as 'final_dqn_model_5.pth'")

# ==============================
# 📊 LOSS VISUALIZATION
# ==============================

plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.grid(True)
plt.savefig("training_loss.png")
print("📊 Loss curve saved as 'training_loss.png'")
plt.show()

print("✅ Environment closed successfully.")
sys.exit()