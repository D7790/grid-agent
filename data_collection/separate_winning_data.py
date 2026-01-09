import pandas as pd
import numpy as np

# Load your data
df = pd.read_pickle("processed_data_fixed.pkl")

REWARD_WIN = 24.0
REWARD_BOMB = -10.0

print("="*60)
print("📊 DATASET ANALYSIS")
print("="*60)

# ==============================
# METHOD 1A: Extract ALL transitions from winning episodes
# ==============================

# Add episode ID to reconstruct episodes
# (Since data is flattened, we need to identify episode boundaries)

episode_ids = []
current_episode = 0

for idx, row in df.iterrows():
    episode_ids.append(current_episode)
    if row['done']:  # Episode ended
        current_episode += 1

df['episode_id'] = episode_ids

print(f"\n📦 Total transitions: {len(df):,}")
print(f"🎮 Total episodes: {current_episode:,}")

# Find winning episodes (episodes with REWARD_WIN)
winning_episodes = df[df['reward'] == REWARD_WIN]['episode_id'].unique()
losing_episodes = df[df['reward'] == REWARD_BOMB]['episode_id'].unique()

print(f"\n✅ Winning episodes: {len(winning_episodes):,}")
print(f"❌ Losing episodes: {len(losing_episodes):,}")

# Extract ALL transitions from winning episodes
winning_data = df[df['episode_id'].isin(winning_episodes)]
losing_data = df[df['episode_id'].isin(losing_episodes)]

print(f"\n📊 Winning Data:")
print(f"   Transitions: {len(winning_data):,}")
print(f"   Episodes: {len(winning_episodes):,}")
print(f"   Avg episode length: {len(winning_data)/len(winning_episodes):.1f}")

print(f"\n📊 Losing Data:")
print(f"   Transitions: {len(losing_data):,}")
print(f"   Episodes: {len(losing_episodes):,}")
print(f"   Avg episode length: {len(losing_data)/len(losing_episodes):.1f}")

# Save separated datasets
winning_data.to_pickle("winning_data.pkl")
losing_data.to_pickle("losing_data.pkl")

print(f"\n💾 Saved:")
print(f"   ✅ winning_data.pkl ({len(winning_data):,} transitions)")
print(f"   ❌ losing_data.pkl ({len(losing_data):,} transitions)")

print("="*60)