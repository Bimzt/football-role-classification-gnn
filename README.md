# Klasifikasi Posisi Pemain Sepak Bola dengan GNN

Proyek UAS Graf Sains Data oleh Kelompok 4 Kelas 2024-A, S1 Sains Data, FMIPA Universitas Negeri Surabaya.

Proyek ini memodelkan jaringan umpan antar pemain menggunakan Graph Neural Network untuk mengklasifikasikan posisi pemain sepak bola (`GK`, `DF`, `MD`, `FW`) pada Wyscout Soccer Match Event Dataset v5.

## Anggota Kelompok
- Daris Ikhwana Khoir Suhaya (Ketua)
- Kevin Febrian Widhiarta
- Bima Setia Sugiharto
- Najmu Tsaqib Arsalan

## Ringkasan Metodologi
- **Konstruksi Graf**: 1 graf mewakili 1 tim dalam 1 pertandingan (3.882 graf). Pemain dengan kurang dari 10 event dikeluarkan beserta busurnya (tersisa 50.807 dari 53.720 node).
- **Fitur Node dan Edge**: 18 fitur statistik agregat per pemain (posisi, volume, umpan, duel dan bertahan, serta aksi lain) dan 2 atribut busur umpan akurat (`log(1 + n)` serta indikator arah 1 untuk umpan asli dan 0 untuk busur balik).
- **Model Utama**: Encoder MLP 2 lapis, 2 lapisan `GATv2Conv` dengan skip connection, dan Classifier Head MLP 2 lapis menggunakan Weighted Cross-Entropy Loss.
- **Pembanding dan Ablasi**: Baseline MLP non-graf, tiga kontrol struktur (Complete Graph, Random Receivers, MLP + Team Mean), skenario tanpa fitur posisi (`F=14`), ablasi tanpa atribut busur, kedalaman 1 sampai 3 lapis, dan `GraphSAGE`.
- **Pembagian Data dan Evaluasi**: Temporal Split 70/15/15 berdasarkan tanggal pertandingan dan Team-Based Split sebagai uji ketahanan, dijalankan pada 5 seed dengan metrik utama Macro-F1 (beserta evaluasi tanpa kelas GK) dan uji signifikansi bootstrap tingkat pertandingan.

## Struktur Proyek
```text
football-role-classification-gnn/
├── data/               # Dataset Wyscout lokal (tidak diunggah ke GitHub)
├── outputs/            # Tabel CSV dan grafik PNG hasil eksekusi
├── CodeGNN.ipynb       # Notebook utama pelatihan dan evaluasi
├── requirements.txt    # Daftar library Python yang dibutuhkan
├── .gitignore
└── README.md
```

## Cara Menjalankan
1. Instal dependensi pada environment Python Anda:
   ```bash
   pip install -r requirements.txt
   ```
2. Letakkan file dataset Wyscout (`events_*.json`, `matches_*.json`, `players.json`, `teams.json`, `eventid2name.csv`) di dalam folder `data/`.
3. Buka dan jalankan [CodeGNN.ipynb](CodeGNN.ipynb) secara berurutan dari awal hingga akhir.