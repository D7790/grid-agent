from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import pandas as pd
import numpy as np
import time
import os
from datetime import datetime

# ==============================
# ⚙️ CONFIGURATION
# ==============================

GAME_HTML_PATH = "web_game.html"
NUM_EPISODES = 5000  # Collect 5000 games
OUTPUT_FILE = "training_data_FIXED.pkl"

# Reward structure
REWARD_SAFE_TILE = 1.0      # +1 for each safe tile
REWARD_BOMB = -10.0         # -10 for hitting bomb
REWARD_WIN = 24.0           # +24 for winning (all safe tiles)

# ==============================
# 🎮 DATA COLLECTOR
# ==============================

class DataCollector:
    def __init__(self, driver):
        self.driver = driver
        self.data = []
        
    def extract_state(self):
        """Extract current game state - which tiles are revealed"""
        state = []
        for i in range(25):
            tile = self.driver.find_element(By.ID, f"t{i}")
            is_revealed = tile.get_attribute("data-revealed") == "true"
            
            if is_revealed:
                classes = tile.get_attribute("class")
                if "safe" in classes:
                    state.append(1)   # Safe tile revealed
                elif "boom" in classes:
                    state.append(-1)  # Bomb revealed
                else:
                    state.append(0)   # Revealed but unknown
            else:
                state.append(0)  # Hidden tile
        
        return state
    
    def get_valid_actions(self, state):
        """Get tiles that haven't been clicked yet"""
        return [i for i in range(25) if state[i] == 0]
    
    def click_tile(self, action):
        """Click a tile and return result"""
        try:
            tile = self.driver.find_element(By.ID, f"t{action}")
            if tile is None:
                return "ERROR"
            
            tile.click()
            time.sleep(0.5)  # Increased wait for animation
            
            # Check for alert first
            try:
                alert = self.driver.switch_to.alert
                alert_text = alert.text
                alert.accept()
                time.sleep(0.3)  # Wait after dismissing alert
                return "BOMB"
            except:
                pass  # No alert
            
            # Check tile class
            try:
                classes = tile.get_attribute("class")
                if classes and "safe" in classes:
                    return "SAFE"
                elif classes and "boom" in classes:
                    return "BOMB"
            except:
                pass
            
            return "SAFE"  # Default to safe if no bomb detected
            
        except Exception as e:
            print(f"      Error in click_tile: {e}")
            return "ERROR"
    
    def play_episode(self, episode_num, strategy="random"):
        """Play one complete game and collect data"""
        print(f"Episode {episode_num}:", end=" ")
        
        # Clear any leftover alerts
        try:
            alert = self.driver.switch_to.alert
            alert.accept()
            time.sleep(0.3)
        except:
            pass
        
        # Reset game
        try:
            reset_btn = self.driver.find_element(By.ID, "resetBtn")
            reset_btn.click()
            time.sleep(0.8)  # Longer wait for reset
        except Exception as e:
            print(f"⚠️ Reset error: {e}")
            return 0, 0
        
        episode_data = []
        steps = 0
        total_reward = 0
        result = None
        
        while steps < 25:
            # Get current state
            try:
                state = self.extract_state()
                valid_actions = self.get_valid_actions(state)
            except Exception as e:
                print(f"⚠️ State error: {e}")
                break
            
            if not valid_actions:
                break
            
            # Choose action based on strategy
            if strategy == "random":
                action = np.random.choice(valid_actions)
            elif strategy == "smart":
                # Slightly better: prefer corners and edges
                corner_edges = [0, 1, 3, 4, 5, 9, 15, 19, 20, 21, 23, 24]
                smart_actions = [a for a in valid_actions if a in corner_edges]
                action = np.random.choice(smart_actions if smart_actions else valid_actions)
            else:
                action = np.random.choice(valid_actions)
            
            # Perform action
            result = self.click_tile(action)
            
            if result == "ERROR":
                print(f"⚠️ Click error on tile {action}")
                break
            
            try:
                next_state = self.extract_state()
            except Exception as e:
                print(f"⚠️ Next state error: {e}")
                break
            
            # Calculate reward and done flag
            if result == "BOMB":
                reward = REWARD_BOMB
                done = True
            elif result == "SAFE":
                reward = REWARD_SAFE_TILE
                # Check if won (24 safe tiles revealed)
                if sum(1 for s in next_state if s == 1) >= 24:
                    reward = REWARD_WIN
                    done = True
                else:
                    done = False
            else:
                reward = 0
                done = False
            
            # Store transition
            episode_data.append({
                'state': state.copy(),
                'action': action,
                'reward': reward,
                'next_state': next_state.copy(),
                'done': done
            })
            
            total_reward += reward
            steps += 1
            
            if done:
                break
        
        # Print episode summary
        if result == "BOMB":
            print(f"💥 LOSS at step {steps}, reward: {total_reward:.1f}")
        elif steps >= 24:
            print(f"🎉 WIN! Steps: {steps}, reward: {total_reward:.1f}")
        else:
            print(f"⚠️ INCOMPLETE - {steps} steps, reward: {total_reward:.1f}")
        
        self.data.extend(episode_data)
        return len(episode_data), total_reward
    
    def save_data(self, filename):
        """Save collected data to pickle file"""
        df = pd.DataFrame(self.data)
        df.to_pickle(filename)
        print(f"\n✅ Saved {len(self.data)} transitions to {filename}")
        
        # Print statistics
        print(f"\n📊 Collection Statistics:")
        print(f"   Total transitions: {len(self.data):,}")
        print(f"   Episodes: {df['done'].sum():,}")
        print(f"   Avg episode length: {len(self.data) / df['done'].sum():.1f}")
        print(f"   Positive rewards: {(df['reward'] > 0).sum():,}")
        print(f"   Negative rewards: {(df['reward'] < 0).sum():,}")
        print(f"   Mean reward: {df['reward'].mean():.3f}")

# ==============================
# 🚀 MAIN EXECUTION
# ==============================

def main():
    print("="*60)
    print("🎮 GRID GAME DATA COLLECTOR (FIXED VERSION)")
    print("="*60)
    
    # Setup browser
    print("\n🌐 Starting browser...")
    driver = webdriver.Chrome()
    
    # Load game
    game_path = os.path.abspath(GAME_HTML_PATH)
    driver.get(f"file:///{game_path}")
    print(f"✅ Game loaded: {GAME_HTML_PATH}")
    
    # Wait for game to load
    WebDriverWait(driver, 10).until(
        EC.presence_of_element_located((By.ID, "grid"))
    )
    time.sleep(2)
    
    # Create collector
    collector = DataCollector(driver)
    
    print(f"\n🎯 Collecting {NUM_EPISODES} episodes...")
    print("="*60)
    
    # Collect data with mixed strategies
    start_time = time.time()
    
    for episode in range(NUM_EPISODES):
        # Use random strategy for variety
        strategy = "random" if episode < NUM_EPISODES * 0.7 else "smart"
        
        try:
            steps, reward = collector.play_episode(episode + 1, strategy=strategy)
            if steps == 0:
                # Episode failed, try to recover
                print("      Recovering...")
                driver.refresh()
                time.sleep(2)
        except KeyboardInterrupt:
            print("\n\n⚠️ Stopped by user!")
            break
        except Exception as e:
            print(f"   ⚠️ Error: {e}")
            # Try to recover
            try:
                driver.refresh()
                time.sleep(2)
            except:
                pass
            continue
        
        # Progress update every 100 episodes
        if (episode + 1) % 100 == 0:
            elapsed = time.time() - start_time
            eps_per_sec = (episode + 1) / elapsed
            eta = (NUM_EPISODES - episode - 1) / eps_per_sec
            print(f"   Progress: {episode+1}/{NUM_EPISODES} ({(episode+1)/NUM_EPISODES*100:.1f}%) | ETA: {eta/60:.1f} min")
    
    # Save data
    print("\n" + "="*60)
    collector.save_data(OUTPUT_FILE)
    
    print("\n" + "="*60)
    print("🏁 Data collection complete!")
    print("="*60)
    print(f"⏱️ Total time: {(time.time() - start_time)/60:.1f} minutes")
    print(f"📁 Data saved to: {OUTPUT_FILE}")
    print(f"\n🚀 Next step: Train your model with this NEW data!")
    print(f"   python train_dqn.py")
    
    # Keep browser open for inspection
    input("\nPress Enter to close browser...")
    driver.quit()

if __name__ == "__main__":
    main()