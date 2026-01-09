# baseline.py
import numpy as np, random
from env_and_dqn import GridEnv

def random_policy_avg(trials=10000):
    env = GridEnv(size=5, n_bombs=1)
    total_gems = 0
    for _ in range(trials):
        s = env.reset(); done=False
        while not done:
            legal = env.legal_actions().tolist()
            a = random.choice(legal)
            s2,r,done,_ = env.step(a)
            if r>0: total_gems += 1
    print("Avg gems per episode (random):", total_gems / trials)

if __name__ == "__main__":
    random_policy_avg(10000)
