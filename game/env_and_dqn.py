# env_and_dqn_stop.py
import numpy as np, random, torch, torch.nn as nn, torch.optim as optim, os
from collections import deque

class GridEnvStop:
    def __init__(self, size=5, n_bombs=1, seed=None):
        self.size = size; self.n = size*size; self.n_bombs = n_bombs
        self.rng = np.random.RandomState(seed)
        self.reset()

    def reset(self):
        idx = np.arange(self.n)
        bombs = self.rng.choice(idx, size=self.n_bombs, replace=False)
        self.bomb_mask = np.zeros(self.n, dtype=np.int8); self.bomb_mask[bombs]=1
        self.state = -1 * np.ones(self.n, dtype=np.int8)  # -1 unknown, 0 gem, 1 bomb
        self.collected = 0
        self.done = False
        return self._obs()

    def _obs(self):
        # float vector: -1 unknown, 0 revealed gem, 1 revealed bomb; plus remaining gems maybe
        return self.state.astype(np.float32)

    def legal_actions(self):
        # tile indices that are unknown plus STOP action index = self.n
        tiles = list(np.where(self.state == -1)[0])
        tiles.append(self.n)  # STOP action is at index n
        return tiles

    def step(self, action):
        # action in [0..n-1] -> pick tile, action == n -> STOP
        if self.done:
            raise RuntimeError("Episode already done")
        if action == self.n:
            # STOP: give reward equal to collected gems, and end
            reward = float(self.collected)  # preserve collected gems
            self.done = True
            return self._obs(), reward, True, {"stopped": True}
        # tile action
        if self.state[action] != -1:
            # invalid repeat -> small penalty
            return self._obs(), -0.5, False, {"invalid": True}
        if self.bomb_mask[action] == 1:
            self.state[action] = 1
            self.done = True
            reward = -10.0  # bomb penalty
            return self._obs(), reward, True, {"bomb": True}
        else:
            self.state[action] = 0
            self.collected += 1
            # reward for gem; stopping later will add collected again if stopped
            return self._obs(), 1.0, False, {}

# simple DQN network for 26 actions (25 tiles + stop)
class DQNNet(nn.Module):
    def __init__(self, n_tiles):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_tiles, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, n_tiles + 1)  # +1 for STOP
        )
    def forward(self,x): return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity=200000): from collections import deque; self.buf=deque(maxlen=capacity)
    def push(self,s,a,r,s2,done): self.buf.append((s,a,r,s2,done))
    def sample(self,b):
        import random
        batch = random.sample(self.buf,b)
        s,a,r,s2,d = zip(*batch)
        return (np.array(s), np.array(a), np.array(r,dtype=np.float32), np.array(s2), np.array(d,dtype=np.uint8))
    def __len__(self): return len(self.buf)

def train(save_path="models/dqn_stop.pth", episodes=30000):
    size=5; n_tiles=size*size; env=GridEnvStop(size=size, n_bombs=1)
    net=DQNNet(n_tiles); target=DQNNet(n_tiles); target.load_state_dict(net.state_dict())
    opt=optim.Adam(net.parameters(), lr=1e-4)
    buf=ReplayBuffer(300000)
    batch_size=128; gamma=0.99
    eps_start, eps_final, eps_decay = 1.0, 0.05, 12000
    min_replay = 2000; step=0; target_update=1000

    for ep in range(episodes):
        s = env.reset(); done=False; ep_reward=0.0
        while not done:
            eps = eps_final + (eps_start - eps_final) * np.exp(-1.0 * step / eps_decay); step += 1
            legal = env.legal_actions()
            if random.random() < eps:
                a = random.choice(legal)
            else:
                with torch.no_grad():
                    s_t = torch.from_numpy(s).unsqueeze(0)
                    q = net(s_t).cpu().numpy().flatten()
                    # mask invalid tiles (revealed)
                    invalid = np.where(s != -1)[0]
                    q[invalid] = -1e9
                    a = int(np.argmax(q))
            s2, r, done, info = env.step(a)
            buf.push(s, a, r, s2, done)
            s = s2; ep_reward += r
            # learn
            if len(buf) > min_replay:
                s_b, a_b, r_b, s2_b, done_b = buf.sample(batch_size)
                s_b_t = torch.from_numpy(s_b); s2_b_t = torch.from_numpy(s2_b)
                a_b_t = torch.from_numpy(a_b).long(); r_b_t = torch.from_numpy(r_b)
                done_b_t = torch.from_numpy(done_b).float()
                q_pred = net(s_b_t).gather(1, a_b_t.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    q_next = target(s2_b_t).max(1)[0]
                    q_target = r_b_t + gamma * q_next * (1.0 - done_b_t)
                loss = nn.MSELoss()(q_pred, q_target)
                opt.zero_grad(); loss.backward(); opt.step()
            if step % target_update == 0:
                target.load_state_dict(net.state_dict())
        if (ep+1) % 500 == 0:
            print(f"Ep {ep+1} | eps {eps:.3f} | ep_reward {ep_reward:.2f} | buf {len(buf)}")
    os.makedirs("models", exist_ok=True); torch.save(net.state_dict(), save_path)
    print("Saved:", save_path)

if __name__ == "__main__":
    train(episodes=8000)  # start smaller for testing
