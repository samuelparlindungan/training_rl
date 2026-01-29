import numpy as np
import json
import time
import threading
import csv
from datetime import datetime
from pathlib import Path

# ============================================================================
# BAGIAN 1: OFFLINE TRAINING (jalankan 1x di Colab/Laptop, save Q_table.npy)
# ============================================================================

class QlearningTrainer:
    """Train Q-learning agent terhadap environment simulasi."""
    
    def __init__(self):
        # Reward from PDF
        self.R_zona = np.array([
            -100, -100, -100, -100, -100,  # pH=0 (Very Low)
            -100,  -5,   10,   -5, -100,   # pH=1 (Low)
            -100,  10,   50,   10, -100,   # pH=2 (Optimal)
            -100,  -5,   10,   -5, -100,   # pH=3 (High)
            -100, -100, -100, -100, -100   # pH=4 (Very High)
        ])
        
        # Action effects (dari PDF Table 3)
        self.action_effects = [
            (0, 0),    # 0: IDLE
            (1, 0),    # 1: pH Up Short
            (2, 0),    # 2: pH Up Long
            (-1, 0),   # 3: pH Down Short
            (-2, 0),   # 4: pH Down Long
            (0, 1),    # 5: Nutrisi Short
            (0, 2),    # 6: Nutrisi Long
            (0, -1),   # 7: Air Short
            (0, -2)    # 8: Air Long
        ]
        
        self.action_names = [
            "IDLE", "pH_UP_SHORT", "pH_UP_LONG",
            "pH_DOWN_SHORT", "pH_DOWN_LONG",
            "NUTRISI_SHORT", "NUTRISI_LONG",
            "AIR_SHORT", "AIR_LONG"
        ]
        
        # Q-Learning params
        self.n_states = 25
        self.n_actions = 9
        self.Q = np.zeros((self.n_states, self.n_actions))
        self.alpha = 0.1
        self.gamma = 0.95
        self.epsilon = 1.0
        self.eps_min = 0.01
        self.eps_decay = 0.995
    
    def encode_state(self, ph_idx, ec_idx):
        """(ph_level, ec_level) -> state_index (0..24)"""
        return ph_idx * 5 + ec_idx
    
    def decode_state(self, s):
        """state_index -> (ph_level, ec_level)"""
        return divmod(s, 5)
    
    def step_env(self, s, a):
        """
        Environment transition with stochastic noise.
        s: state index (0..24)
        a: action index (0..8)
        Returns: (s_next, reward, done)
        """
        ph, ec = self.decode_state(s)
        d_ph, d_ec = self.action_effects[a]
        
        # Add stochastic noise: 70% accurate, 15% overshoot, 15% undershoot
        if d_ph != 0:
            noise_ph = np.random.choice([-1, 0, 1], p=[0.15, 0.70, 0.15])
            d_ph += noise_ph
        
        if d_ec != 0:
            noise_ec = np.random.choice([-1, 0, 1], p=[0.15, 0.70, 0.15])
            d_ec += noise_ec
        
        # Clip to valid range
        new_ph = np.clip(ph + d_ph, 0, 4)
        new_ec = np.clip(ec + d_ec, 0, 4)
        s_next = self.encode_state(int(new_ph), int(new_ec))
        
        # Reward = R_zona - action_penalty
        action_penalty = 0 if a == 0 else 1
        r = self.R_zona[s_next] - action_penalty
        
        # Terminal if reached optimal state + IDLE
        done = (s_next == 12) and (a == 0)
        
        return s_next, r, done
    
    def train(self, n_episodes=15000, verbose=True):
        """Train Q-learning agent."""
        np.random.seed(42)
        rewards_history = []
        
        print(f"Training {n_episodes} episodes...")
        for ep in range(n_episodes):
            s = np.random.randint(0, self.n_states)
            ep_reward = 0
            
            for step in range(100):  # max_steps
                # Epsilon-greedy
                if np.random.rand() < self.epsilon:
                    a = np.random.randint(0, self.n_actions)
                else:
                    a = np.argmax(self.Q[s])
                
                # Environment step
                s_next, r, done = self.step_env(s, a)
                
                # Q-learning update
                best_next_q = np.max(self.Q[s_next])
                td_target = r + self.gamma * best_next_q
                td_error = td_target - self.Q[s, a]
                self.Q[s, a] += self.alpha * td_error
                
                s = s_next
                ep_reward += r
                
                if done:
                    break
            
            rewards_history.append(ep_reward)
            
            # Decay epsilon
            if self.epsilon > self.eps_min:
                self.epsilon *= self.eps_decay
            
            if verbose and (ep + 1) % 2000 == 0:
                avg_reward = np.mean(rewards_history[-1000:])
                print(f"  Episode {ep+1}/{n_episodes} | "
                      f"Avg reward (1k): {avg_reward:.2f} | eps: {self.epsilon:.3f}")
        
        print(f"\n✓ Training complete. Final avg reward: {np.mean(rewards_history[-1000:]):.2f}")
        return self.Q, rewards_history
    
    def save_model(self, q_table_path="Q_table.npy", policy_path="policy.json"):
        """Save trained Q-table and policy."""
        np.save(q_table_path, self.Q)
        
        policy = {}
        for s in range(self.n_states):
            best_a = int(np.argmax(self.Q[s]))
            ph, ec = self.decode_state(s)
            policy[str(s)] = {
                "state_idx": s,
                "ph_level": int(ph),
                "ec_level": int(ec),
                "best_action": best_a,
                "action_name": self.action_names[best_a],
                "q_value": float(self.Q[s, best_a])
            }
        
        with open(policy_path, "w") as f:
            json.dump(policy, f, indent=2)
        
        print(f"✓ Saved Q_table to {q_table_path}")
        print(f"✓ Saved policy to {policy_path}")
        
        # Print Q-max grid visualization
        q_max_grid = np.max(self.Q, axis=1).reshape(5, 5)
        print("\nQ-Max Grid (optimal value per state):")
        print("     VL     L      Opt    H      VH")
        labels = ["VL", "L", "Opt", "H", "VH"]
        for i, label in enumerate(labels):
            print(f"{label:>3} {q_max_grid[i,0]:7.1f} {q_max_grid[i,1]:7.1f} "
                  f"{q_max_grid[i,2]:7.1f} {q_max_grid[i,3]:7.1f} {q_max_grid[i,4]:7.1f}")

trainer = QlearningTrainer()
Q_table, rewards_history = trainer.train(n_episodes=15000, verbose=True)
trainer.save_model(q_table_path='Q_table.npy', policy_path='policy.json')
