import numpy as np
import pandas as pd
from datetime import datetime

# ==============================
# 🚀 ULTRA-FAST SYNTHETIC DATA GENERATION
# ==============================
# This simulates the game WITHOUT browser - MUCH faster!
# Perfect for rapid iteration and testing

NUM_EPISODES = 1000000
OUTPUT_FILE = "training_data_SYNTHETIC.pkl"

REWARD_SAFE = 1.0
REWARD_BOMB = -10.0
REWARD_WIN = 24.0

print("="*60)
print("🚀 ULTRA-FAST SYNTHETIC DATA GENERATOR")
print("="*60)
print("\nGenerating game data without browser (instant!)...")

def simulate_game():
    """Simulate one game of grid mines"""
    # Random bomb position
    bomb_pos = np.random.randint(0, 25)
    
    # State: 0 = hidden, 1 = safe, -1 = bomb
    state = [0] * 25
    
    # Random strategy: click random tiles until bomb or win
    available = list(range(25))
    episode_data = []
    
    steps = 0
    while available and steps < 25:
        # Choose random tile
        action = np.random.choice(available)
        available.remove(action)
        
        # Next state
        next_state = state.copy()
        
        if action == bomb_pos:
            # Hit bomb!
            next_state[action] = -1
            reward = REWARD_BOMB
            done = True
            
            episode_data.append({
                'state': state.copy(),
                'action': action,
                'reward': reward,
                'next_state': next_state,
                'done': done
            })
            break
        else:
            # Safe tile
            next_state[action] = 1
            state[action] = 1
            
            # Check if won (24 safe tiles)
            if sum(1 for s in next_state if s == 1) >= 24:
                reward = REWARD_WIN
                done = True
            else:
                reward = REWARD_SAFE
                done = False
            
            episode_data.append({
                'state': state.copy(),
                'action': action,
                'reward': reward,
                'next_state': next_state,
                'done': done
            })
            
            if done:
                break
        
        steps += 1
    
    return episode_data

# Generate data
print(f"Generating {NUM_EPISODES} episodes...")
all_data = []
wins = 0
losses = 0

for ep in range(NUM_EPISODES):
    episode_data = simulate_game()
    all_data.extend(episode_data)
    
    # Check result
    if episode_data[-1]['reward'] == REWARD_WIN:
        wins += 1
    else:
        losses += 1
    
    if (ep + 1) % 1000 == 0:
        print(f"   Generated {ep+1}/{NUM_EPISODES} episodes...")

# Save to pickle
df = pd.DataFrame(all_data)
df.to_pickle(OUTPUT_FILE)

print("\n" + "="*60)
print("✅ COMPLETE!")
print("="*60)
print(f"📦 Total transitions: {len(all_data):,}")
print(f"🎮 Episodes: {NUM_EPISODES:,}")
print(f"   Wins: {wins} ({wins/NUM_EPISODES*100:.1f}%)")
print(f"   Losses: {losses} ({losses/NUM_EPISODES*100:.1f}%)")
print(f"   Avg episode length: {len(all_data)/NUM_EPISODES:.1f}")
print(f"\n💾 Saved to: {OUTPUT_FILE}")
print("\n📊 Data Statistics:")
print(f"   Positive rewards: {(df['reward'] > 0).sum():,}")
print(f"   Negative rewards: {(df['reward'] < 0).sum():,}")
print(f"   Mean reward: {df['reward'].mean():.3f}")
print(f"   Episodes completed: {df['done'].sum():,}")

print("\n🚀 Ready to train!")
print(f"   python train_dqn.py  # Use df = pd.read_pickle('{OUTPUT_FILE}')")
print("="*60)