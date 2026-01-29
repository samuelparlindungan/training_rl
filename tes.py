import pandas as pd
import time

# ==========================================
# 1. SETUP (Q-Table Masih Kosong)
# ==========================================

# Nama-nama 9 Aksi
action_names = [
    "0. IDLE", 
    "1. pH Up Short", "2. pH Up Long", 
    "3. pH Down Short", "4. pH Down Long",
    "5. Nutrisi Short", "6. Nutrisi Long",
    "7. Air Baku Short", "8. Air Baku Long"
]

# Kita fokus hanya di State 3 (pH Very Low)
# Inisialisasi tabel dengan angka 0.0
q_table = pd.DataFrame(0.0, index=["State 3"], columns=action_names)

print("📊 KONDISI AWAL Q-TABLE (STATE 3):")
print(q_table)
print("\n" + "="*60 + "\n")
print("🤖 MULAI SIMULASI BERTAMA (Step-by-Step)...")
print("   Kondisi Air: pH 4.0 (Sangat Asam/Kritis)")
print("   Target: pH 6.0 (Optimal)")
print("\n" + "="*60 + "\n")

# ==========================================
# 2. LOGIKA HASIL (ENVIRONMENT)
# ==========================================
def hitung_hasil(aksi_ke):
    """Menentukan Reward berdasarkan logika fisika di State 3"""
    
    # --- KASUS A: IDLE (Diam) ---
    if aksi_ke == 0:
        # Masih di Zona Kritis (-100), Biaya Energi (0)
        return -100.0, "Bahaya! Jangan diam saat kritis."

    # --- KASUS B: pH UP (Obat Benar) ---
    elif aksi_ke == 1: # Short
        # Masuk Zona Sub-Optimal (+10), Biaya (-1) -> Total +9
        return 9.0, "Bagus (Naik ke Zona Aman/Low)."
        
    elif aksi_ke == 2: # Long
        # Masuk Zona Target (+50), Biaya (-1) -> Total +49
        return 49.0, "LUAR BIASA! (Langsung ke Target)."

    # --- KASUS C: pH DOWN (Obat Salah) ---
    elif aksi_ke in [3, 4]:
        # Zona Kritis (-100), Biaya (-1) -> Total -101
        return -101.0, "Bodoh! Sudah asam malah ditambah asam."

    # --- KASUS D: LAINNYA (Nutrisi/Air) ---
    else:
        # Zona Kritis (-100), Biaya (-1) -> Total -101
        return -101.0, "Salah Obat! pH tidak berubah."

# ==========================================
# 3. LOOP SIMULASI BERTAMA (0 s/d 8)
# ==========================================

for i in range(9):
    nama_aksi = action_names[i]
    
    print(f"⏳ STEP {i+1}: Agen mencoba aksi '{nama_aksi}'...")
    time.sleep(1) # Jeda biar dramatis
    
    # 1. Dapatkan Nilai dari Lingkungan
    nilai_reward, komentar = hitung_hasil(i)
    
    # 2. Catat ke Tabel (Update)
    q_table.loc["State 3", nama_aksi] = nilai_reward
    
    # 3. Tampilkan Laporan
    print(f"   -> Efek: {komentar}")
    print(f"   -> Nilai dicatat: {nilai_reward}")
    
    # Tampilkan tabel yang update sebagian
    print(f"   📊 Update Tabel Sementara:")
    print(q_table.iloc[:, :i+1]) # Tampilkan kolom yang sudah diisi saja
    print("-" * 50 + "\n")

# ==========================================
# 4. HASIL AKHIR
# ==========================================
print("="*60)
print("✅ SIMULASI SELESAI!")
print("Ini adalah Q-Table Final untuk State 3 setelah mencoba semua aksi:")
print("="*60)
print(q_table.T) # Transpose biar enak dibaca
