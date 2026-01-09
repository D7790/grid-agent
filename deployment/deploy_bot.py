import torch
import torch.nn as nn
import numpy as np
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.service import Service
from selenium.common.exceptions import NoAlertPresentException, UnexpectedAlertPresentException
import time
import os
import csv
from datetime import datetime

# ==============================
# 🧠 DQN MODEL DEFINITION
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

# ==============================
# ⚙️ CONFIGURATION
# ==============================

# Model parameters - ADJUST THESE BASED ON YOUR TRAINING
STATE_DIM = 25  # 5x5 grid = 25 tiles
ACTION_DIM = 25  # 25 possible actions (one for each tile)
MODEL_PATH = "final_dqn_model_5.pth"
GAME_HTML_PATH = "web_game.html"  # Path to your HTML file

# Testing parameters
NUM_EPISODES = 50  # Number of games to play
DELAY_BETWEEN_CLICKS = 0.5  # seconds
DELAY_BETWEEN_GAMES = 2  # seconds

# Results tracking
RESULTS_FILE = f"game_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

# ==============================
# 🎮 GAME STATE EXTRACTOR
# ==============================

class GridGameBot:
    def __init__(self, model, driver):
        self.model = model
        self.driver = driver
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
    
    def dismiss_any_alert(self):
        """Dismiss any alert if present"""
        try:
            alert = self.driver.switch_to.alert
            alert.accept()
            return True
        except NoAlertPresentException:
            return False
        
    def extract_state(self):
        """Extract current game state from the grid"""
        # First, dismiss any alert that might be blocking
        self.dismiss_any_alert()
        
        state = []
        
        try:
            for i in range(25):
                tile = self.driver.find_element(By.ID, f"t{i}")
                is_revealed = tile.get_attribute("data-revealed") == "true"
                
                if is_revealed:
                    # Check if it's safe or bomb
                    classes = tile.get_attribute("class")
                    if "safe" in classes:
                        state.append(1)  # Safe tile
                    elif "boom" in classes:
                        state.append(-1)  # Bomb tile
                    else:
                        state.append(0)  # Unknown
                else:
                    state.append(0)  # Hidden tile
        except UnexpectedAlertPresentException:
            # If alert appears during extraction, dismiss it and retry
            self.dismiss_any_alert()
            return self.extract_state()
        
        return np.array(state, dtype=np.float32)
    
    def get_valid_actions(self, state):
        """Get list of tiles that haven't been clicked yet"""
        valid_actions = []
        for i in range(25):
            if state[i] == 0:  # Hidden tile
                valid_actions.append(i)
        return valid_actions
    
    def select_action(self, state):
        """Use model to select best action"""
        valid_actions = self.get_valid_actions(state)
        
        if not valid_actions:
            return None  # No more moves
        
        # Get Q-values from model
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
            q_values = self.model(state_tensor).cpu().numpy()[0]
        
        # Mask invalid actions (already revealed tiles)
        q_values_masked = q_values.copy()
        for i in range(25):
            if i not in valid_actions:
                q_values_masked[i] = -float('inf')
        
        # Select action with highest Q-value
        action = np.argmax(q_values_masked)
        
        return action
    
    def perform_action(self, action):
        """Click on a tile"""
        try:
            tile = self.driver.find_element(By.ID, f"t{action}")
            tile.click()
            time.sleep(DELAY_BETWEEN_CLICKS)
        except UnexpectedAlertPresentException:
            # Alert appeared after click, dismiss it
            self.dismiss_any_alert()
    
    def check_game_over(self):
        """Check if game ended (bomb clicked)"""
        # Wait a moment for alert to appear if bomb was clicked
        time.sleep(0.3)
        
        # Check for alert (bomb clicked)
        try:
            WebDriverWait(self.driver, 1).until(EC.alert_is_present())
            alert = self.driver.switch_to.alert
            alert_text = alert.text
            alert.accept()
            
            if "Boom" in alert_text or "boom" in alert_text.lower():
                return True, "LOSS"
            else:
                return True, "WIN"
                
        except:
            pass  # No alert present
        
        # No alert, check if all safe tiles are revealed
        try:
            state = self.extract_state()
            num_revealed = np.sum(state != 0)
            
            # Check if won (all safe tiles revealed)
            if num_revealed >= 24:  # 24 safe tiles revealed (1 bomb left)
                return True, "WIN"
            
        except Exception as e:
            print(f"   ⚠️ Error checking state: {e}")
            return False, None
        
        return False, None
    
    def reset_game(self):
        """Click reset button to start new game"""
        # Dismiss any lingering alerts
        self.dismiss_any_alert()
        
        try:
            reset_btn = self.driver.find_element(By.ID, "resetBtn")
            reset_btn.click()
            time.sleep(DELAY_BETWEEN_GAMES)
        except UnexpectedAlertPresentException:
            self.dismiss_any_alert()
            reset_btn = self.driver.find_element(By.ID, "resetBtn")
            reset_btn.click()
            time.sleep(DELAY_BETWEEN_GAMES)

# ==============================
# 🚀 MAIN EXECUTION
# ==============================

def main():
    print("="*60)
    print("🎮 GRID GAME AI BOT - DEPLOYMENT")
    print("="*60)
    
    # Load model
    print(f"\n📥 Loading model from {MODEL_PATH}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DQN(STATE_DIM, ACTION_DIM)
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("✅ Model loaded successfully!")
    except FileNotFoundError:
        print(f"❌ Model file not found: {MODEL_PATH}")
        print("Please train your model first!")
        return
    
    # Setup Selenium
    print("\n🌐 Starting browser...")
    
    # Configure Chrome options
    options = webdriver.ChromeOptions()
    options.add_experimental_option('excludeSwitches', ['enable-logging'])
    
    driver = webdriver.Chrome(options=options)
    
    # Load game
    game_path = os.path.abspath(GAME_HTML_PATH)
    driver.get(f"file:///{game_path}")
    print(f"✅ Game loaded from: {game_path}")
    
    # Wait for game to load
    WebDriverWait(driver, 10).until(
        EC.presence_of_element_located((By.ID, "grid"))
    )
    time.sleep(2)
    
    # Create bot
    bot = GridGameBot(model, driver)
    
    # Prepare results tracking
    results = []
    wins = 0
    losses = 0
    
    print(f"\n🎯 Starting {NUM_EPISODES} episodes...\n")
    print("="*60)
    
    # Play episodes
    for episode in range(NUM_EPISODES):
        print(f"\n📍 Episode {episode + 1}/{NUM_EPISODES}")
        
        # Reset game
        if episode > 0:
            bot.reset_game()
        
        steps = 0
        game_over = False
        result = None
        
        # Play until game over
        while not game_over and steps < 25:
            try:
                # Get current state
                state = bot.extract_state()
                
                # Select action
                action = bot.select_action(state)
                
                if action is None:
                    print("   ⚠️ No more valid actions!")
                    break
                
                # Perform action
                print(f"   Step {steps + 1}: Clicking tile t{action}")
                bot.perform_action(action)
                
                # Check if game ended
                game_over, result = bot.check_game_over()
                steps += 1
                
                if game_over:
                    if result == "WIN":
                        print(f"   🎉 WIN! Survived {steps} clicks!")
                        wins += 1
                    else:
                        print(f"   💥 LOSS! Hit bomb at step {steps}")
                        losses += 1
                    break
                    
            except Exception as e:
                print(f"   ❌ Error during episode: {e}")
                losses += 1
                result = "ERROR"
                break
        
        # Record results
        results.append({
            'episode': episode + 1,
            'result': result if result else 'INCOMPLETE',
            'steps': steps,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
        
        if wins + losses > 0:
            print(f"   Current Record: {wins} wins, {losses} losses ({wins/(wins+losses)*100:.1f}% win rate)")
    
    # Save results
    print("\n" + "="*60)
    print("💾 Saving results...")
    
    with open(RESULTS_FILE, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['episode', 'result', 'steps', 'timestamp'])
        writer.writeheader()
        writer.writerows(results)
    
    print(f"✅ Results saved to: {RESULTS_FILE}")
    
    # Final statistics
    print("\n" + "="*60)
    print("📊 FINAL STATISTICS")
    print("="*60)
    print(f"Total Episodes: {NUM_EPISODES}")
    print(f"Wins: {wins} ({wins/NUM_EPISODES*100:.1f}%)")
    print(f"Losses: {losses} ({losses/NUM_EPISODES*100:.1f}%)")
    
    if wins > 0:
        avg_steps_wins = np.mean([r['steps'] for r in results if r['result'] == 'WIN'])
        print(f"Average steps in winning games: {avg_steps_wins:.1f}")
    
    if losses > 0:
        avg_steps_losses = np.mean([r['steps'] for r in results if r['result'] == 'LOSS'])
        print(f"Average steps before hitting bomb: {avg_steps_losses:.1f}")
    
    print("\n🎯 Random baseline would be ~4% win rate (1/25 chance)")
    if NUM_EPISODES > 0 and wins/NUM_EPISODES > 0.04:
        print(f"✅ Your model is {(wins/NUM_EPISODES)/0.04:.1f}x better than random!")
    else:
        print("⚠️ Your model is performing at or below random baseline")
    
    print("\n" + "="*60)
    print("🏁 Testing complete!")
    print("="*60)
    
    # Keep browser open for inspection
    input("\nPress Enter to close browser...")
    driver.quit()

if __name__ == "__main__":
    main()