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
        # 1. Penyesuaian Reward Berdasarkan Tabel 3.6 Dokumen B600
        # -120 (Kritis Ekstrem), -80 (Kritis), -5 (Transisi), +10 (Sub-Opt), +50 (Goal)
        self.rewards = np.array([
            -120, -80, -80, -80, -120, # pH VL
            -80,  -5,   10,   -5, -80,   # pH L
            -80,  10,   50,   10, -80,   # pH Opt
            -80,  -5,   10,   -5, -80,   # pH H
            -120, -80, -80, -80, -120  # pH VH
        ])

        # 2. Definisi Aksi Berdasarkan Tabel 3.4 Dokumen B600
        self.actions = [
            (0, 0), (1, 0), (2, 0), (-1, 0), (-2, 0), # Idle, pH Up S/L, pH Dw S/L
            (0, 1), (0, 2), (0, -1), (0, -2)          # Nut S/L, Air S/L
        ]
        
        self.action_labels = [
            "IDLE", "pH UP (S)", "pH UP (L)", 
            "pH DW (S)", "pH DW (L)", 
            "NUT (S)", "NUT (L)", 
            "AIR (S)", "AIR (L)"
        ]

        self.n_states = 25
        self.n_actions = 9
        self.q_table = np.zeros((self.n_states, self.n_actions))
        
        # Hyperparameters Sesuai Bab 2.3.2 Dokumen B600
        self.alpha = 0.1     # Learning Rate
        self.gamma = 0.95    # Discount Factor
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995 

    def get_next_state(self, state_idx, action_idx):
        ph_row, ec_col = divmod(state_idx, 5)
        d_ph, d_ec = self.actions[action_idx]
        
        # Simulasi noise lingkungan (10% deviasi) sesuai file asli
        if d_ph != 0 and np.random.rand() < 0.1: d_ph += np.random.choice([-1, 1])
        if d_ec != 0 and np.random.rand() < 0.1: d_ec += np.random.choice([-1, 1])

        new_ph = np.clip(ph_row + d_ph, 0, 4)
        new_ec = np.clip(ec_col + d_ec, 0, 4)
        return int((new_ph * 5) + new_ec)

    def train(self, episodes=10000):
        print("🚀 Memulai Training sesuai Standar B600...")
        reward_history = []
        
        for ep in range(episodes):
            state = np.random.randint(0, 25)
            total_reward = 0
            done = False
            steps = 0
            
            while not done and steps < 100:
                if np.random.rand() < self.epsilon:
                    action = np.random.randint(0, 9)
                else:
                    action = np.argmax(self.q_table[state])
                
                next_state = self.get_next_state(state, action)
                
                # Logika Terminal: Capai Target (12) dan memilih IDLE (0)
                if next_state == 12 and action == 0:
                    reward = 50
                    done = True
                else:
                    # Penalti Aksi (-1) untuk mendorong efisiensi
                    cost = 0 if action == 0 else 1
                    reward = self.rewards[next_state] - cost
                
                # Update Q-Table (Persamaan Bellman)
                old_val = self.q_table[state, action]
                next_max = np.max(self.q_table[next_state])
                self.q_table[state, action] = old_val + self.alpha * (reward + self.gamma * next_max - old_val)
                
                state = next_state
                total_reward += reward
                steps += 1
            
            reward_history.append(total_reward)
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
                
        return reward_history

# ==============================================================================
# EKSEKUSI DAN VISUALISASI LENGKAP
# ==============================================================================
trainer = HydroponicTrainer()
history = trainer.train(episodes=10000) 

sns.set(style="whitegrid", context="paper", font_scale=1.2)

# --- GRAFIK 1: KONVERGENSI ---
plt.figure(figsize=(10, 6))
plt.plot(history, color='lightgray', alpha=0.4, label='Reward Raw')
moving_avg = pd.Series(history).rolling(window=150).mean()
plt.plot(moving_avg, color='blue', linewidth=2, label='Moving Average (150 eps)')
plt.title('Grafik Konvergensi Pelatihan (B600 Standard)', fontweight='bold')
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.legend()
plt.savefig(os.path.join(output_folder, '1_grafik_konvergensi.png'), dpi=300)
plt.show()

# --- GRAFIK 2: Q-TABLE HEATMAP ---
plt.figure(figsize=(12, 10))
sns.heatmap(trainer.q_table, cmap="RdYlGn", xticklabels=trainer.action_labels, 
            yticklabels=[f"State {i+1}" for i in range(25)])
plt.title('Visualisasi Q-Table Lengkap', fontweight='bold')
plt.savefig(os.path.join(output_folder, '2_heatmap_qtable_lengkap.png'), dpi=300)
plt.show()

# --- GRAFIK 3: STATE VALUE MAP (5x5) ---
value_grid = np.max(trainer.q_table, axis=1).reshape(5, 5)
plt.figure(figsize=(8, 7))
sns.heatmap(value_grid, annot=True, fmt=".0f", cmap="RdYlGn", 
            xticklabels=["VL", "L", "Opt", "H", "VH"], 
            yticklabels=["VL", "L", "Opt", "H", "VH"])
plt.title('Peta Nilai Keadaan (State Value 5x5)', fontweight='bold')
plt.savefig(os.path.join(output_folder, '3_peta_nilai_state_5x5.png'), dpi=300)
plt.show()

print("\n✅ Training selesai dan seluruh gambar telah disimpan.")