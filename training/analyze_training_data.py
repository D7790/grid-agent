import pandas as pd
import numpy as np
from collections import Counter

# Load your training data
df = pd.read_pickle("processed_data_fixed.pkl")

print("="*60)
print("🔍 TRAINING DATA ANALYSIS")
print("="*60)

# Parse states
def safe_parse(x):
    if isinstance(x, str):
        return eval(x)
    return x

states = np.vstack(df["state"].apply(safe_parse).values)
actions = df["action"].values
rewards = df["reward"].values
dones = df["done"].astype(bool).values

print(f"\n📦 Dataset Overview:")
print(f"   Total samples: {len(df):,}")
print(f"   State dimension: {states.shape[1]}")
print(f"   Unique actions: {len(np.unique(actions))}")

# Action distribution
action_counts = Counter(actions)
print(f"\n🎯 Action Distribution:")
for action, count in sorted(action_counts.items())[:10]:
    print(f"   Action {action}: {count:,} times ({count/len(actions)*100:.1f}%)")

# Reward analysis
print(f"\n💰 Reward Distribution:")
print(f"   Positive rewards: {(rewards > 0).sum():,} ({(rewards > 0).sum()/len(rewards)*100:.1f}%)")
print(f"   Negative rewards: {(rewards < 0).sum():,} ({(rewards < 0).sum()/len(rewards)*100:.1f}%)")
print(f"   Zero rewards: {(rewards == 0).sum():,} ({(rewards == 0).sum()/len(rewards)*100:.1f}%)")
print(f"   Min reward: {rewards.min():.4f}")
print(f"   Max reward: {rewards.max():.4f}")
print(f"   Mean reward: {rewards.mean():.4f}")

# Episodes analysis
num_episodes = dones.sum()
avg_episode_length = len(df) / max(num_episodes, 1)
print(f"\n🎮 Episode Statistics:")
print(f"   Total episodes: {num_episodes:,}")
print(f"   Average episode length: {avg_episode_length:.1f} steps")

# Check for patterns in states
print(f"\n🔍 State Analysis:")
# Count how many states are "empty" (all zeros)
empty_states = np.all(states == 0, axis=1).sum()
print(f"   Empty states (all zeros): {empty_states:,} ({empty_states/len(states)*100:.1f}%)")

# Check state diversity
unique_states = len(np.unique(states, axis=0))
print(f"   Unique states: {unique_states:,} ({unique_states/len(states)*100:.1f}%)")

# Sample some episodes
print(f"\n📝 Sample Episode Analysis:")
episode_starts = np.where(np.concatenate([[True], dones[:-1]]))[0][:5]
for i, start_idx in enumerate(episode_starts):
    # Find episode end
    episode_dones = np.where(dones[start_idx:])[0]
    if len(episode_dones) > 0:
        end_idx = start_idx + episode_dones[0]
        episode_length = end_idx - start_idx + 1
        episode_actions = actions[start_idx:end_idx+1]
        episode_rewards = rewards[start_idx:end_idx+1]
        
        print(f"\n   Episode {i+1}:")
        print(f"      Length: {episode_length} steps")
        print(f"      Actions: {episode_actions.tolist()}")
        print(f"      Rewards: {episode_rewards.tolist()}")
        print(f"      Total reward: {episode_rewards.sum():.2f}")

# Critical check: Are states actually different or all the same?
print(f"\n⚠️ CRITICAL CHECKS:")
state_variance = states.var(axis=0)
print(f"   State feature variance: min={state_variance.min():.6f}, max={state_variance.max():.6f}")
if state_variance.max() < 0.01:
    print("   ❌ WARNING: States have very low variance - they might all be similar!")

# Check if actions are correlated with rewards
action_reward_correlation = np.corrcoef(actions, rewards)[0, 1]
print(f"   Action-Reward correlation: {action_reward_correlation:.4f}")
if abs(action_reward_correlation) < 0.1:
    print("   ❌ WARNING: Actions and rewards are not correlated - model can't learn!")

print("\n" + "="*60)
print("🎯 DIAGNOSIS")
print("="*60)

issues_found = []

if (rewards > 0).sum() / len(rewards) < 0.1:
    issues_found.append("❌ Very few positive rewards - model can't learn what's good")

if unique_states / len(states) > 0.5:
    issues_found.append("❌ Too many unique states - model can't generalize")

if empty_states / len(states) > 0.5:
    issues_found.append("❌ Most states are empty - not enough information")

if abs(action_reward_correlation) < 0.1:
    issues_found.append("❌ No correlation between actions and rewards")

if len(issues_found) > 0:
    print("\n⚠️ ISSUES FOUND:")
    for issue in issues_found:
        print(f"   {issue}")
    print("\n💡 RECOMMENDATION: Your training data may not be suitable for learning.")
    print("   The game might be too random, or data collection has issues.")
else:
    print("\n✅ Training data looks reasonable.")
    print("   The poor performance might be due to model architecture or hyperparameters.")

print("\n" + "="*60)