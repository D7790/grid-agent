import os
import time
import threading
import json

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

import torch
import torch.nn as nn
import numpy as np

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

# ==============================
# ⚙️ CONFIG
# ==============================

STATE_DIM = 25
ACTION_DIM = 25
MODEL_PATH = "final_dqn_model_4.pth"
COOKIES_FILE = "stake_cookies.json"

NUM_EPISODES = 10
DELAY_BETWEEN_CLICKS = 1.0
DELAY_BETWEEN_GAMES = 3.0

BOT_PROFILE = os.path.join(os.getcwd(), "chrome_bot_profile")

# ==============================
# 🎛️ CONTROLS
# ==============================

class BotController:
    def __init__(self):
        self.paused = False
        self.stopped = False
        self.lock = threading.Lock()
    def pause(self):
        with self.lock:
            self.paused = True
            print("\n" + "="*60, flush=True)
            print("⏸️  BOT PAUSED", flush=True)
            print("="*60, flush=True)
    def resume(self):
        with self.lock:
            self.paused = False
            print("\n" + "="*60, flush=True)
            print("▶️  BOT RESUMED", flush=True)
            print("="*60, flush=True)
    def stop(self):
        with self.lock:
            self.stopped = True
            print("\n" + "="*60, flush=True)
            print("🛑 BOT STOPPED BY USER", flush=True)
            print("="*60, flush=True)
    def is_paused(self):
        with self.lock:
            return self.paused
    def is_stopped(self):
        with self.lock:
            return self.stopped
    def wait_if_paused(self):
        while self.is_paused() and not self.is_stopped():
            time.sleep(0.2)

def keyboard_listener(controller):
    print("\n" + "="*60, flush=True)
    print("⌨️  CONTROLS: [P] Pause/Resume | [S] Stop | [H] Help", flush=True)
    print("="*60 + "\n", flush=True)
    try:
        import msvcrt
        is_windows = True
    except ImportError:
        is_windows = False
    while not controller.is_stopped():
        try:
            if is_windows and msvcrt.kbhit():
                key = msvcrt.getch().decode('utf-8', errors='ignore').upper()
                if key == 'P':
                    controller.resume() if controller.is_paused() else controller.pause()
                elif key == 'S':
                    controller.stop()
                elif key == 'H':
                    print("\n" + "="*60, flush=True)
                    print("⌨️  CONTROLS: [P] Pause/Resume | [S] Stop | [H] Help", flush=True)
                    print("="*60 + "\n", flush=True)
            time.sleep(0.1)
        except Exception:
            time.sleep(0.1)

# ==============================
# 🧩 STAKE SELECTORS
# ==============================

STAKE_TILE_SELECTORS = [
    "button[class*='Mines']",
    "[class*='tile']",
    "button[data-role='grid-tile']",
    "[class*='mines']",
    "div[role='button'][class*='tile']",
]

# ==============================
# 🎮 GAME BOT
# ==============================

class GameBot:
    def __init__(self, model, driver, controller):
        self.model = model
        self.driver = driver
        self.controller = controller
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
    def wait_for_game_ready(self):
        time.sleep(0.5)
    def extract_state(self):
        state = np.zeros(25, dtype=np.float32)
        try:
            tiles = []
            for sel in STAKE_TILE_SELECTORS:
                tiles = self.driver.find_elements(By.CSS_SELECTOR, sel)
                if len(tiles) >= 25:
                    break
            if len(tiles) == 0:
                print("   ⚠️ No tiles found!", flush=True)
                return state
            for i, tile in enumerate(tiles[:25]):
                try:
                    classes = (tile.get_attribute("class") or "").lower()
                    aria = (tile.get_attribute("aria-label") or "").lower()
                    if any(k in classes for k in ["revealed", "clicked", "active", "open"]):
                        if any(k in (classes + aria) for k in ["safe", "gem", "diamond"]):
                            state[i] = 1
                        elif any(k in (classes + aria) for k in ["mine", "bomb"]):
                            state[i] = -1
                        else:
                            state[i] = 1
                    else:
                        state[i] = 0
                except:
                    state[i] = 0
        except Exception as e:
            print(f"   ⚠️ State error: {e}", flush=True)
        return state
    def get_valid_actions(self, state):
        return [i for i in range(25) if state[i] == 0]
    def select_action(self, state):
        valid = self.get_valid_actions(state)
        if not valid:
            return None
        with torch.no_grad():
            q = self.model(torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)).cpu().numpy()[0]
        q_masked = q.copy()
        for i in range(25):
            if i not in valid:
                q_masked[i] = -float('inf')
        return int(np.argmax(q_masked))
    def perform_action(self, action):
        try:
            tiles = []
            for sel in STAKE_TILE_SELECTORS:
                tiles = self.driver.find_elements(By.CSS_SELECTOR, sel)
                if len(tiles) >= 25:
                    break
            if action >= len(tiles):
                print(f"   ❌ Tile {action} not found", flush=True)
                return
            tile = tiles[action]
            self.driver.execute_script("arguments[0].scrollIntoView({block:'center'});", tile)
            time.sleep(0.1)
            try:
                tile.click()
            except:
                self.driver.execute_script("arguments[0].click();", tile)
            print(f"   ✅ Clicked tile {action}", flush=True)
            time.sleep(DELAY_BETWEEN_CLICKS)
        except Exception as e:
            print(f"   ❌ Click error: {e}", flush=True)
    def check_game_over(self):
        try:
            txt = (self.driver.find_element(By.TAG_NAME, "body").text or "").lower()
            if any(t in txt for t in ["game over", "busted", "boom"]):
                return True, "LOSS"
            if any(t in txt for t in ["cashout", "win"]):
                return True, "WIN"
            st = self.extract_state()
            if np.sum(st != 0) >= 24:
                return True, "WIN"
        except Exception as e:
            print(f"   ⚠️ Check error: {e}", flush=True)
        return False, None
    def reset_game(self):
        try:
            btn = WebDriverWait(self.driver, 6).until(
                EC.element_to_be_clickable((By.XPATH, "//button[contains(.,'Bet') or contains(.,'Play')]"))
            )
            btn.click()
            print("   🎮 New game", flush=True)
            time.sleep(DELAY_BETWEEN_GAMES)
        except Exception as e:
            print(f"   ⚠️ Reset error: {e}", flush=True)

# ==============================
# 🍪 COOKIE LOADER
# ==============================

def load_cookies_into_driver(driver, cookies_file):
    """Load cookies from JSON file into driver"""
    with open(cookies_file, 'r') as f:
        cookies = json.load(f)
    
    # Navigate to domain first
    driver.get("https://stake.com")
    time.sleep(2)
    
    # Add each cookie
    for cookie in cookies:
        try:
            # Selenium format
            cookie_dict = {
                'name': cookie['name'],
                'value': cookie['value'],
                'domain': cookie['domain'],
                'path': cookie.get('path', '/'),
                'secure': cookie.get('secure', False),
                'httpOnly': cookie.get('httpOnly', False)
            }
            if 'expiry' in cookie and cookie['expiry']:
                cookie_dict['expiry'] = cookie['expiry']
            
            driver.add_cookie(cookie_dict)
        except Exception as e:
            print(f"   ⚠️ Cookie error: {e}")
    
    print("✅ Cookies loaded - you should be logged in!")

# ==============================
# 🚀 MAIN
# ==============================

def main():
    print("="*60, flush=True)
    print("🎮 STAKE MINES BOT - COOKIE METHOD (NO MANUAL START!)", flush=True)
    print("="*60, flush=True)
    print("Uses YOUR cookies - you're already logged in!", flush=True)
    print("="*60, flush=True)

    # Check cookies exist
    if not os.path.exists(COOKIES_FILE):
        print(f"\n❌ {COOKIES_FILE} not found!", flush=True)
        print("Run export_cookies.py first to export your Stake cookies.", flush=True)
        return

    controller = BotController()

    # Load model
    print("\n📥 Loading model...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 Device: {device}", flush=True)
    model = DQN(STATE_DIM, ACTION_DIM)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"✅ Model loaded", flush=True)
    except FileNotFoundError:
        print(f"❌ Model not found: {MODEL_PATH}", flush=True)
        return

    # Start Chrome with bot profile
    print("\n🌐 Starting Chrome...", flush=True)
    if not os.path.exists(BOT_PROFILE):
        os.makedirs(BOT_PROFILE)
    
    options = webdriver.ChromeOptions()
    options.add_argument(f"--user-data-dir={BOT_PROFILE}")
    options.add_argument("--start-maximized")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option('excludeSwitches', ['enable-automation', 'enable-logging'])
    options.add_experimental_option('useAutomationExtension', False)
    
    try:
        driver = webdriver.Chrome(options=options)
        print("✅ Chrome started", flush=True)
    except Exception as e:
        print(f"❌ Chrome error: {e}", flush=True)
        return

    # Load cookies to log in
    print("\n🍪 Loading your Stake cookies...", flush=True)
    load_cookies_into_driver(driver, COOKIES_FILE)

    # Navigate to Mines
    print("\n🎮 Navigating to Mines...", flush=True)
    driver.get("https://stake.com/casino/games/mines")
    time.sleep(3)

    # Manual confirmation
    print("\n" + "="*60, flush=True)
    print("✅ CHECK THE BROWSER", flush=True)
    print("="*60, flush=True)
    print("• Are you logged in? (cookies should have logged you in!)", flush=True)
    print("• Is the Mines board visible (25 tiles)?", flush=True)
    print("• Complete any verification if needed", flush=True)
    print("="*60, flush=True)
    print(">>> Press ENTER to START THE BOT <<<", flush=True)
    input()

    # Start keyboard listener
    listener_thread = threading.Thread(target=keyboard_listener, args=(controller,), daemon=True)
    listener_thread.start()

    # Start bot
    bot = GameBot(model, driver, controller)
    bot.wait_for_game_ready()

    wins, losses = 0, 0
    print(f"\n🎯 Starting {NUM_EPISODES} games...\n", flush=True)
    print("="*60, flush=True)

    for episode in range(NUM_EPISODES):
        if controller.is_stopped():
            break
        print(f"\n📍 Game {episode + 1}/{NUM_EPISODES}", flush=True)
        controller.wait_if_paused()
        if controller.is_stopped():
            break

        if episode > 0:
            bot.reset_game()

        steps = 0
        game_over = False

        while not game_over and steps < 24:
            if controller.is_stopped():
                break
            controller.wait_if_paused()
            if controller.is_stopped():
                break
            try:
                state = bot.extract_state()
                action = bot.select_action(state)
                if action is None:
                    print("   ⚠️ No moves", flush=True)
                    break
                print(f"   Step {steps + 1}: Tile {action}", flush=True)
                bot.perform_action(action)
                game_over, result = bot.check_game_over()
                steps += 1
                if game_over:
                    if result == "WIN":
                        print(f"   🎉 WIN! {steps} tiles!", flush=True)
                        wins += 1
                    else:
                        print(f"   💥 LOSS at {steps}", flush=True)
                        losses += 1
                    break
            except Exception as e:
                print(f"   ❌ Error: {e}", flush=True)
                break

        if wins + losses > 0:
            wr = wins / (wins + losses) * 100
            print(f"   📊 {wins}W / {losses}L ({wr:.1f}%)", flush=True)

    print("\n" + "="*60, flush=True)
    print("📊 FINAL STATS", flush=True)
    print("="*60, flush=True)
    print(f"Games: {wins + losses}", flush=True)
    print(f"Wins: {wins}", flush=True)
    print(f"Losses: {losses}", flush=True)
    if wins + losses > 0:
        print(f"Win Rate: {wins/(wins+losses)*100:.1f}%", flush=True)
    print("="*60, flush=True)

    controller.stop()
    print("\nPress Enter to close...", flush=True)
    input()
    try:
        driver.quit()
    except:
        pass

if __name__ == "__main__":
    main()