import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

# ==============================================================================
# PERSIAPAN FOLDER OUTPUT (Agar file gambar rapi)
# ==============================================================================
output_folder = "hasil_gambar_skripsi"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
    print(f"📂 Membuat folder baru: '{output_folder}'")
else:
    print(f"📂 Menggunakan folder yang sudah ada: '{output_folder}'")

# ==============================================================================
# BAGIAN 1: ENVIRONMENT & AGENT (Sama seperti sebelumnya)
# ==============================================================================
class HydroponicTrainer:
    def __init__(self):
        # Definisi Reward
        self.rewards = np.array([
            -100, -100, -100, -100, -100, # pH VL
            -100,  -5,   10,   -5, -100,  # pH L
            -100,  10,   50,   10, -100,  # pH Opt
            -100,  -5,   10,   -5, -100,  # pH H
            -100, -100, -100, -100, -100  # pH VH
        ])

        # Definisi Aksi (d_ph, d_ec)
        self.actions = [
            (0, 0), (1, 0), (2, 0), (-1, 0), (-2, 0),
            (0, 1), (0, 2), (0, -1), (0, -2)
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
        
        # Hyperparameters (Diatur agar cepat konvergen untuk demo)
        self.alpha = 0.5
        self.gamma = 0.9
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.997 # Decay sedikit diperlambat

    def get_next_state(self, state_idx, action_idx):
        ph_row, ec_col = divmod(state_idx, 5)
        d_ph, d_ec = self.actions[action_idx]
        
        # Sedikit noise agar realistis
        if d_ph != 0 and np.random.rand() < 0.1: d_ph += np.random.choice([-1, 1])
        if d_ec != 0 and np.random.rand() < 0.1: d_ec += np.random.choice([-1, 1])

        new_ph = np.clip(ph_row + d_ph, 0, 4)
        new_ec = np.clip(ec_col + d_ec, 0, 4)
        next_state = (new_ph * 5) + new_ec
        return int(next_state)

    def train(self, episodes=5000):
        print("🚀 Memulai Training Simulasi...")
        reward_history = []
        
        for ep in range(episodes):
            state = np.random.randint(0, 25)
            total_reward = 0
            done = False
            steps = 0
            
            while not done and steps < 50:
                if np.random.rand() < self.epsilon:
                    action = np.random.randint(0, 9)
                else:
                    action = np.argmax(self.q_table[state])
                
                next_state = self.get_next_state(state, action)
                
                if state == 12 and action == 0:
                    reward = 50
                    done = True
                else:
                    cost = 0 if action == 0 else 1
                    reward = self.rewards[next_state] - cost
                
                old_value = self.q_table[state, action]
                next_max = np.max(self.q_table[next_state])
                new_value = old_value + self.alpha * (reward + self.gamma * next_max - old_value)
                self.q_table[state, action] = new_value
                
                state = next_state
                total_reward += reward
                steps += 1
            
            reward_history.append(total_reward)
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
                
        print("✅ Training Selesai!")
        return reward_history

# ==============================================================================
# BAGIAN 2: EKSEKUSI DAN VISUALISASI (+ SAVE GAMBAR)
# ==============================================================================

# 1. Lakukan Training
trainer = HydroponicTrainer()
# Gunakan 5000 episode agar grafik konvergensi terlihat lebih jelas dari minus ke plus
history = trainer.train(episodes=5000) 

# Setting Style
sns.set(style="whitegrid", context="paper", font_scale=1.2)

# --- GRAFIK 1: REWARD HISTORY (KONVERGENSI) ---
plt.figure(figsize=(10, 6))
plt.plot(history, color='lightgray', alpha=0.4, label='Reward Asli (Raw)')
window_size = 150
moving_avg = pd.Series(history).rolling(window=window_size).mean()
plt.plot(moving_avg, color='blue', linewidth=2.5, label=f'Rata-rata Bergerak ({window_size} eps)')

plt.title('Grafik Konvergensi Pelatihan (Reward History)', fontweight='bold')
plt.xlabel('Episode')
plt.ylabel('Total Akumulasi Reward per Episode')
plt.legend()
plt.tight_layout()

# --- SIMPAN GAMBAR 1 ---
nama_file_1 = os.path.join(output_folder, '1_grafik_konvergensi.png')
plt.savefig(nama_file_1, dpi=300, bbox_inches='tight')
print(f"💾 Gambar 1 disimpan: {nama_file_1}")
plt.show() 


# --- GRAFIK 2: Q-TABLE HEATMAP (LENGKAP 25x9) ---
plt.figure(figsize=(12, 10))
# Menggunakan mask untuk menonjolkan nilai positif (opsional, agar visual lebih bersih)
sns.heatmap(trainer.q_table, cmap="RdYlGn", annot=False, cbar=True,
            linewidths=0.1, linecolor='gray',
            xticklabels=trainer.action_labels, 
            yticklabels=[f"State {i+1}" for i in range(25)])

plt.title('Visualisasi Q-Table Lengkap (25 State x 9 Aksi)', fontweight='bold')
plt.xlabel('Aksi (Actions)')
plt.ylabel('Kondisi (States)')
plt.tight_layout()

# --- SIMPAN GAMBAR 2 ---
nama_file_2 = os.path.join(output_folder, '2_heatmap_qtable_lengkap.png')
plt.savefig(nama_file_2, dpi=300, bbox_inches='tight')
print(f"💾 Gambar 2 disimpan: {nama_file_2}")
plt.show()


# --- GRAFIK 3: STATE VALUE MAP (5x5 GRID) ---
value_grid = np.max(trainer.q_table, axis=1).reshape(5, 5)

plt.figure(figsize=(8, 7))
ph_labels = ["VL (0)", "L (1)", "Opt (2)", "H (3)", "VH (4)"]
ec_labels = ["VL (0)", "L (1)", "Opt (2)", "H (3)", "VH (4)"]

# fmt=".0f" agar angkanya bulat (tidak ada koma) biar rapi di kotak kecil
sns.heatmap(value_grid, annot=True, fmt=".0f", cmap="RdYlGn", 
            linewidths=1, linecolor='black', cbar_kws={'label': 'Nilai Maksimum Q (V*)'},
            xticklabels=ec_labels, yticklabels=ph_labels)

plt.title('Peta Nilai Keadaan (State Value 5x5)', fontweight='bold')
plt.xlabel('Level EC')
plt.ylabel('Level pH')
plt.tight_layout()

# --- SIMPAN GAMBAR 3 ---
nama_file_3 = os.path.join(output_folder, '3_peta_nilai_state_5x5.png')
plt.savefig(nama_file_3, dpi=300, bbox_inches='tight')
print(f"💾 Gambar 3 disimpan: {nama_file_3}")
plt.show()

print("\n✅ SEMUA GAMBAR BERHASIL DISIMPAN DI FOLDER:", output_folder)
