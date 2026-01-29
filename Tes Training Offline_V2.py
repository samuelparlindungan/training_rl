import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

# ==============================================================================
# PERSIAPAN FOLDER OUTPUT
# ==============================================================================
output_folder = "hasil_gambar_skripsi"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

class HydroponicTrainer:
    def __init__(self):
        # 1. Penyesuaian Reward Sesuai Tabel 3.6 Dokumen B600
        # Formula: R(t+1) = Rzona(S t+1) 
        # Tidak ada pengurangan cost/penalty aksi 
        self.rewards = np.array([
            -120, -80, -80, -80, -120, # State 1-5 (pH VL) [cite: 430]
            -80,  -5,   10,   -5,  -80,  # State 6-10 (pH L) [cite: 430]
            -80,   10,  50,   10,  -80,  # State 11-15 (pH Opt) [cite: 430]
            -80,  -5,   10,   -5,  -80,  # State 16-20 (pH H) [cite: 430]
            -120, -80, -80, -80, -120  # State 21-25 (pH VH) [cite: 430]
        ])

        # 2. Definisi Aksi Sesuai Tabel 3.4 Dokumen B600 [cite: 400]
        self.actions = [
            (0, 0), (1, 0), (2, 0), (-1, 0), (-2, 0),
            (0, 1), (0, 2), (0, -1), (0, -2)
        ]
        
        self.action_labels = [
            "IDLE", "pH UP (S)", "pH UP (L)", "pH DW (S)", "pH DW (L)", 
            "NUT (S)", "NUT (L)", "AIR (S)", "AIR (L)"
        ]

        self.n_states = 25
        self.n_actions = 9
        self.q_table = np.zeros((self.n_states, self.n_actions))
        
        # Hyperparameters Sesuai Bab 2.3.2 
        self.alpha = 0.1     # Learning Rate (α)
        self.gamma = 0.95    # Discount Factor (γ)
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995 

    def get_next_state(self, state_idx, action_idx):
        ph_row, ec_col = divmod(state_idx, 5)
        d_ph, d_ec = self.actions[action_idx]
        
        # Noise lingkungan sesuai realisme simulasi
        if d_ph != 0 and np.random.rand() < 0.1: d_ph += np.random.choice([-1, 1])
        if d_ec != 0 and np.random.rand() < 0.1: d_ec += np.random.choice([-1, 1])

        new_ph = np.clip(ph_row + d_ph, 0, 4)
        new_ec = np.clip(ec_col + d_ec, 0, 4)
        return int((new_ph * 5) + new_ec)

    def train(self, episodes=5000):
        print("🚀 Memulai Training Offline (Murni Standar B600)...")
        reward_history = []
        
        for ep in range(episodes):
            state = np.random.randint(0, 25)
            total_reward = 0
            done = False
            steps = 0
            
            while not done and steps < 100:
                # Epsilon-Greedy Policy
                if np.random.rand() < self.epsilon:
                    action = np.random.randint(0, 9)
                else:
                    action = np.argmax(self.q_table[state])
                
                next_state = self.get_next_state(state, action)
                
                # SESUAI B600: Reward hanya diambil dari zona state berikutnya 
                reward = self.rewards[next_state] 
                
                # Update Q-Table (Persamaan Bellman) [cite: 265, 266]
                old_val = self.q_table[state, action]
                next_max = np.max(self.q_table[next_state])
                self.q_table[state, action] = old_val + self.alpha * (reward + self.gamma * next_max - old_val)
                
                # Kondisi Selesai: Jika mencapai target (State 13 / Index 12) [cite: 387]
                if next_state == 12:
                    done = True
                
                state = next_state
                total_reward += reward
                steps += 1
            
            reward_history.append(total_reward)
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
                
        return reward_history

# ==============================================================================
# EKSEKUSI DAN VISUALISASI
# ==============================================================================
trainer = HydroponicTrainer()
history = trainer.train(episodes=5000) 

sns.set(style="whitegrid", context="paper", font_scale=1.2)

# Grafik Konvergensi
plt.figure(figsize=(10, 6))
moving_avg = pd.Series(history).rolling(window=150).mean()
plt.plot(history, color='lightgray', alpha=0.3, label='Raw Reward')
plt.plot(moving_avg, color='blue', linewidth=2, label='Moving Average (150 eps)')
plt.title('Grafik Konvergensi Pelatihan (Sesuai Metodologi B600)', fontweight='bold')
plt.xlabel('Episode')
plt.ylabel('Total Akumulasi Reward')
plt.legend()
plt.savefig(os.path.join(output_folder, '1_grafik_konvergensi.png'), dpi=300, bbox_inches='tight')

# Heatmap Q-Table
plt.figure(figsize=(12, 10))
sns.heatmap(trainer.q_table, cmap="RdYlGn", center=0, 
            xticklabels=trainer.action_labels, 
            yticklabels=[f"State {i+1}" for i in range(25)])
plt.title('Visualisasi Q-Table Lengkap (Tabel 3.5 B600)', fontweight='bold')
plt.xlabel('Aksi (Actions)')
plt.ylabel('Kondisi (States)')
plt.savefig(os.path.join(output_folder, '2_heatmap_qtable_lengkap.png'), dpi=300, bbox_inches='tight')

print(f"\n✅ Training selesai. Logic mengikuti R(t+1) = Rzona(S t+1).")