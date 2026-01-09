import pandas as pd
import numpy as np

# === Load dataset ===
df = pd.read_csv("merged_dataset.csv")

# --- Clean column names ---
df.columns = df.columns.str.strip().str.lower()

print("📊 Columns found:", list(df.columns))

# === Helper functions ===
def parse_action(tile_id):
    """Extract tile number from 't10' -> 10."""
    try:
        return int(str(tile_id).replace("t", ""))
    except:
        return -1

def parse_state(state_str):
    """Convert textual grid info to numeric vector."""
    state_vec = []
    if isinstance(state_str, str):
        state_str = state_str.replace("[", "").replace("]", "").replace("'", "").split(",")
        for s in state_str:
            s = s.strip().lower()
            if "bomb" in s:
                state_vec.append(-1)
            elif "revealed" in s or "safe" in s:
                state_vec.append(1)
            else:
                state_vec.append(0)
    else:
        state_vec = [0] * 25
    return state_vec

def compute_reward(result):
    """Assign reward based on click result."""
    if "boom" in result.lower():
        return -10
    else:
        return +1

# === Identify correct column names dynamically ===
state_col = None
for col in df.columns:
    if "grid_state" in col:
        state_col = col
        break

if state_col is None:
    raise ValueError("❌ No column with 'grid_state' found in CSV!")

# === Process each row ===
processed = []
for idx, row in df.iterrows():
    episode = row.get("episode", 0)
    action = parse_action(row.get("tile_clicked", "t0"))
    state = parse_state(row[state_col])
    reward = compute_reward(str(row[state_col]))
    done = 1 if reward < 0 else 0
    processed.append([episode, state, action, reward, done])

# === Save processed data ===
processed_df = pd.DataFrame(processed, columns=["episode", "state", "action", "reward", "done"])
processed_df.to_pickle("processed_data.pkl")

print("✅ Dataset processed and saved as 'processed_data.pkl'")
print(f"📦 Total samples: {len(processed_df)}")

