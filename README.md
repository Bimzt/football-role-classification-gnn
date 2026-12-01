# Klasifikasi Peran Pemain Sepak Bola dengan GNN

Proyek **Graf Sains Data** (Kelompok 4 - Kelas 2024-A, S1 Sains Data, FMIPA Universitas Negeri Surabaya).

Proyek ini membangun model **Graph Neural Network (GNN)** untuk mengklasifikasikan peran pemain sepak bola (`GK`, `DF`, `MD`, `FW`) berdasarkan jaringan umpan antar pemain menggunakan **Wyscout Soccer Match Event Dataset v5**.

## Anggota Kelompok
- **Daris Ikhwana Khoir Suhaya** (Ketua)
- **Kevin Febrian Widhiarta**
- **Bima Setia Sugiharto**
- **Najmu Tsaqib Arsalan**

## Ringkasan Metodologi
- **Jenis Tugas**: *Node Prediction* (*Inductive Learning*, 1 graf = 1 tim dalam 1 pertandingan).
- **Konstruksi Graf**:
  - **Node**: Pemain dengan 18 fitur statistik agregat
  - **Edge**: Umpan akurat terarah berbobot antar pemain dengan 2 fitur: `log(1 + frekuensi umpan)` dan indikator arah.
  - **Label**: Posisi pemain `GK`, `DF`, `MD`, `FW`.
- **Arsitektur Model**: Encoder MLP 2 lapis → 2 lapis `GATv2Conv` dengan *skip connection* → Classifier Head MLP 2 lapis, dilatih menggunakan *Weighted Cross-Entropy Loss*.
- **Pembanding & Evaluasi**: Dibandingkan dengan baseline non-graf menggunakan metrik utama **Macro-F1** serta *confusion matrix*.

## Dataset
Dataset menggunakan **Wyscout Soccer Match Event Dataset v5** dari sumber Figshare

Untuk menjalankan proyek secara lokal, letakkan file dataset (`events_*.json`, `matches_*.json`, `players.json`, `teams.json`, `eventid2name.csv`) ke dalam folder `data/`:

```text
football-role-classification-gnn/
├── data/          
├── .gitignore
└── README.md
```