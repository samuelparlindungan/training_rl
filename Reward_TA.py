import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==== 1. Definisi State & Reward dari Fix_Reward_Update ====
# Encoding state: ph_idx*5 + ec_idx, dengan ph_idx, ec_idx ∈ {0..4}
# Reward zona (R_zona) diambil dari Tabel 4 (25 state) di PDF
# Urutan state: (ph=0, ec=0..4), (ph=1, ec=0..4), ..., (ph=4, ec=0..4)
R_zona = np.array([
    # ph = 0 (Very Low pH)
    -100, -100, -100, -100, -100,
    # ph = 1 (Low)
    -100,  -5,   10,   -5, -100,
    # ph = 2 (Optimal)
    -100,  10,   50,   10, -100,
    # ph = 3 (High)
    -100,  -5,   10,   -5, -100,
    # ph = 4 (Very High)
    -100, -100, -100, -100, -100
])

def action_penalty(a: int) -> int:
    """0 jika IDLE, 1 jika pompa ON."""
    return 0 if a == 0 else 1

# ==== 2. Definisi aksi dan efeknya ke state (model sederhana) ====
# 9 aksi: 0..8
# (d_ph, d_ec) dalam indeks diskrit (bukan nilai pH/EC real)
action_effects = [
    ( 0,  0),  # 0: IDLE
    (+1,  0),  # 1: pH Up Short
    (+2,  0),  # 2: pH Up Long
    (-1,  0),  # 3: pH Down Short
    (-2,  0),  # 4: pH Down Long
    ( 0, +1),  # 5: Nutrisi Short (EC naik)
    ( 0, +2),  # 6: Nutrisi Long
    ( 0, -1),  # 7: Air Baku Short (EC turun)
    ( 0, -2),  # 8: Air Baku Long
]

def decode_state(s: int):
    ph_idx = s // 5
    ec_idx = s % 5
    return ph_idx, ec_idx

def encode_state(ph_idx: int, ec_idx: int) -> int:
    return ph_idx * 5 + ec_idx

def step_env(s: int, a: int):
    """Transisi environment sederhana: s, a -> s_next, reward, done."""
    ph_idx, ec_idx = decode_state(s)
    d_ph, d_ec = action_effects[a]

    new_ph = np.clip(ph_idx + d_ph, 0, 4)
    new_ec = np.clip(ec_idx + d_ec, 0, 4)
    s_next = encode_state(new_ph, new_ec)

    # Reward total: R_zona - P_aksi
    r = R_zona[s_next] - action_penalty(a)

    # Opsional: definisikan terminal jika sudah di target (state optimal) & IDLE
    done = (s_next == 12) and (a == 0)  # state 12 = ph=2, ec=2 (Optimal-Optimal)

    return s_next, r, done

# ==== 3. Q-Learning ====
n_states = 25
n_actions = 9
Q = np.zeros((n_states, n_actions))

alpha = 0.1    # learning rate
gamma = 0.95   # discount factor
epsilon = 1.0  # epsilon-greedy awal
eps_min = 0.01
eps_decay = 0.995

n_episodes = 10000
max_steps = 100

rewards_history = []

for ep in range(n_episodes):
    # mulai dari state random
    s = np.random.randint(0, n_states)
    ep_reward = 0

    for t in range(max_steps):
        # Epsilon-greedy policy
        if np.random.rand() < epsilon:
            a = np.random.randint(0, n_actions)
        else:
            a = np.argmax(Q[s])

        s_next, r, done = step_env(s, a)

        # Q-learning update
        best_next_q = np.max(Q[s_next])
        td_target = r + gamma * best_next_q
        td_error = td_target - Q[s, a]
        Q[s, a] += alpha * td_error

        s = s_next
        ep_reward += r

        if done:
            break

    rewards_history.append(ep_reward)

    # Decay epsilon
    if epsilon > eps_min:
        epsilon *= eps_decay

    # Logging sederhana setiap 1000 episode
    if (ep + 1) % 1000 == 0:
        avg_last = np.mean(rewards_history[-500:])
        print(f"Episode {ep+1}, avg reward (last 500): {avg_last:.2f}, eps={epsilon:.3f}")

# ==== 4. Policy akhir ====
action_names = [
    "IDLE",
    "pH Up Short",
    "pH Up Long",
    "pH Down Short",
    "pH Down Long",
    "Nutrisi Short",
    "Nutrisi Long",
    "Air Short",
    "Air Long",
]

print("\nPolicy terbaik per state (ph_idx, ec_idx):")
for s in range(n_states):
    ph_idx, ec_idx = decode_state(s)
    best_a = np.argmax(Q[s])
    print(f"State {s:2d} (pH={ph_idx}, EC={ec_idx}) -> {action_names[best_a]} "
          f"(Q={Q[s, best_a]:.2f})")

import matplotlib.pyplot as plt
import seaborn as sns

# Visualisasi Q-Table (Nilai Maksimum setiap State)
# Mengubah Q-Table (25 baris) menjadi Grid 5x5
q_max_grid = np.max(Q, axis=1).reshape(5, 5)

plt.figure(figsize=(8, 6))
sns.heatmap(q_max_grid, annot=True, fmt=".1f", cmap="RdYlGn", 
            xticklabels=["VL", "L", "Opt", "H", "VH"],
            yticklabels=["VL", "L", "Opt", "H", "VH"])

plt.title("Visualisasi Value (Nilai Pengetahuan) Agen Q-Learning")
plt.xlabel("Level EC")
plt.ylabel("Level pH")
plt.show()
