# Klasifikasi Posisi Pemain Sepak Bola dengan Graph Neural Network

Proyek UAS Graf Sains Data oleh Kelompok 4 Kelas 2024-A, S1 Sains Data, FMIPA Universitas Negeri Surabaya.

Proyek ini memodelkan jaringan umpan antar pemain menggunakan Graph Attention Network v2 (GATv2) untuk mengklasifikasikan posisi pemain sepak bola yaitu GK, DF, MD, dan FW pada Wyscout Soccer Match Event Dataset versi 5.

## Pertanyaan Penelitian

Seberapa besar perubahan Macro-F1 pada klasifikasi posisi umum pemain GK, DF, MD, dan FW ketika struktur jaringan umpan terarah berbobot dimodelkan dengan GNN dibandingkan model non-graf pada fitur statistik yang sama.

## Ringkasan Hasil

1. Dataset terdiri atas 1.941 pertandingan yang diolah menjadi 3.882 graf tim dengan 50.807 node tersaring dan kepadatan graf 64,32 persen.
2. Pada skenario fitur lengkap F=18, model GATv2 meraih Macro-F1 0,8820 dan mengungguli Baseline MLP 0,8723 secara signifikan pada uji bootstrap dengan selisih +0,0111 dan p sama dengan 0,000, namun belum berbeda signifikan dari tiga kontrol struktur karena fitur koordinat posisi sudah sangat dominan.
3. Pada skenario tanpa fitur posisi F=14, model GATv2 meraih Macro-F1 0,8655 dan mengungguli Baseline MLP 0,8124 dengan selisih +0,0550 serta mengalahkan seluruh kontrol struktur secara signifikan dengan p sama dengan 0,000, membuktikan bahwa pola umpan antar pemain membawa sinyal peran yang kuat.

## Latar Belakang dan Tujuan

Posisi formal pemain pada daftar susunan pemain sering belum menggambarkan peran nyatanya di lapangan karena banyak pemain memiliki fungsi hibrid, misalnya bek sayap yang aktif menyerang atau gelandang yang bermain di lini depan. Proyek ini bertujuan untuk membangun graf jaringan umpan per tim per pertandingan, mengukur kontribusi struktur umpan terhadap klasifikasi posisi dengan pembanding non-graf dan tiga kontrol struktur, menguji kontribusi tiap komponen melalui uji ablasi dan uji ketahanan pada tim baru, serta menelusuri kandidat pemain hibrid melalui analisis kesalahan.

## Dataset dan Konstruksi Graf

Dataset bersumber dari Wyscout Soccer Match Event Dataset versi 5 pada repositori Figshare di https://doi.org/10.6084/m9.figshare.c.4415000 dengan cakupan lima liga klub top Eropa musim 2017/2018 serta Euro 2016 dan Piala Dunia 2018. Lima berkas utama yang digabungkan adalah `players.json`, `teams.json`, `eventid2name.csv`, `matches_*.json`, dan `events_*.json`.

![Ontologi dan Topologi Graf](outputs/ontologi_topologi_graf.png)

Aturan konstruksi graf dan pra-proses:
- Jenis graf bersifat homogen dengan satu jenis node yaitu pemain dan satu jenis relasi utama yaitu umpan akurat `passes_to` dengan tag 1801 beserta busur balik `rev_passes_to`.
- Setiap busur memiliki dua atribut yaitu `log(1 + n)` dan indikator arah bernilai 1 untuk umpan asli serta 0 untuk busur balik.
- Setiap node memiliki 18 fitur statistik agregat yang meliputi 4 fitur posisi, 1 fitur volume, 5 fitur umpan, 4 fitur duel dan bertahan, serta 4 fitur aksi lainnya.
- Pemain dengan kurang dari 10 event dikeluarkan beserta busurnya sehingga node berkurang dari 53.720 menjadi 50.807 node dengan kehilangan tiap kelas di bawah 10 persen.
- Pembagian utama memakai temporal split 70 persen latih, 15 persen validasi, dan 15 persen uji berdasarkan tanggal pertandingan, ditambah team-based split sebagai uji ketahanan dengan 0 irisan tim.
- StandardScaler dan bobot kelas invers frekuensi selalu dihitung hanya dari data latih.

![Contoh Graf Jaringan Umpan](outputs/eda_02_contoh_graf_jaringan_umpan.png)

## Arsitektur Model dan Eksperimen

![Arsitektur Model GATv2Net](outputs/arsitektur_gnn_gatv2.png)

Seluruh model menggunakan NodeEncoder dan ClassifierHead yang identik sehingga perbedaan performa berasal murni dari proses message passing:
- `NodeEncoder`: dua lapisan linear berdimensi 64 dengan BatchNorm1d, ReLU, dan Dropout 0,3.
- `GATv2Net`: dua lapisan GATv2Conv dengan 4 head x 16 pada lapisan pertama dan 1 head x 64 pada lapisan kedua, `edge_dim = 2`, self-loop bernilai rata-rata, skip-sum dari keluaran encoder, BatchNorm1d, LeakyReLU 0,2, dan Dropout 0,3.
- `ClassifierHead`: dua lapisan linear dari dimensi 64 ke 32 lalu ke 4 kelas posisi.
- `BaselineMLP`: menghubungkan NodeEncoder langsung ke ClassifierHead tanpa lapisan graf.
- Kontrol struktur: Complete Graph beratribut seragam, Randomized Receivers dengan penerima diacak, dan MLP ditambah rata-rata fitur rekan setim.
- Pelatihan: Weighted Cross-Entropy Loss, optimizer Adam dengan pencarian grid pada validasi, batch size 32 graf, maksimum 200 epoch, early stopping patience 20, dan evaluasi 5 seed.

## Hasil Utama dan Uji Bootstrap

| Skenario | Model | Macro-F1 | Macro-F1 No GK | Accuracy | F1 GK | F1 DF | F1 MD | F1 FW |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F=18 Lengkap | GATv2 Utama | 0,8820 ± 0,0014 | 0,8427 ± 0,0019 | 0,8606 ± 0,0018 | 1,000 | 0,940 | 0,805 | 0,783 |
| F=18 Lengkap | Baseline MLP | 0,8723 ± 0,0020 | 0,8297 ± 0,0026 | 0,8485 ± 0,0021 | 1,000 | 0,928 | 0,792 | 0,769 |
| F=18 Lengkap | Complete Graph | 0,8825 ± 0,0025 | 0,8434 ± 0,0033 | 0,8614 ± 0,0033 | 1,000 | 0,937 | 0,810 | 0,784 |
| F=18 Lengkap | Random Recv | 0,8828 ± 0,0014 | 0,8437 ± 0,0018 | 0,8617 ± 0,0023 | 1,000 | 0,937 | 0,810 | 0,784 |
| F=18 Lengkap | MLP + TeamMean | 0,8800 ± 0,0011 | 0,8401 ± 0,0015 | 0,8584 ± 0,0015 | 1,000 | 0,935 | 0,807 | 0,778 |
| F=14 Tanpa Posisi | GATv2 Utama | 0,8655 ± 0,0027 | 0,8210 ± 0,0035 | 0,8397 ± 0,0034 | 0,999 | 0,916 | 0,779 | 0,768 |
| F=14 Tanpa Posisi | Baseline MLP | 0,8124 ± 0,0014 | 0,7505 ± 0,0016 | 0,7695 ± 0,0014 | 0,998 | 0,828 | 0,679 | 0,745 |
| F=14 Tanpa Posisi | Complete Graph | 0,8400 ± 0,0043 | 0,7868 ± 0,0057 | 0,8044 ± 0,0057 | 0,999 | 0,862 | 0,733 | 0,765 |
| F=14 Tanpa Posisi | Random Recv | 0,8368 ± 0,0022 | 0,7827 ± 0,0029 | 0,8007 ± 0,0028 | 0,999 | 0,860 | 0,725 | 0,762 |
| F=14 Tanpa Posisi | MLP + TeamMean | 0,8282 ± 0,0012 | 0,7712 ± 0,0015 | 0,7889 ± 0,0011 | 0,999 | 0,843 | 0,710 | 0,761 |

| Skenario | Perbandingan Bootstrap | Selisih Macro-F1 | 95% CI | p-value | Signifikan |
|---|---|---:|---|---:|:---:|
| F=18 Lengkap | GATv2 vs Baseline MLP | +0,0111 | +0,0069 s.d. +0,0156 | 0,000 | Ya |
| F=18 Lengkap | GATv2 vs Complete Graph | -0,0003 | -0,0036 s.d. +0,0031 | 0,818 | Tidak |
| F=18 Lengkap | GATv2 vs Random Recv | -0,0021 | -0,0053 s.d. +0,0013 | 0,218 | Tidak |
| F=18 Lengkap | GATv2 vs MLP + TeamMean | +0,0017 | -0,0018 s.d. +0,0055 | 0,380 | Tidak |
| F=14 Tanpa Posisi | GATv2 vs Baseline MLP | +0,0550 | +0,0492 s.d. +0,0610 | 0,000 | Ya |
| F=14 Tanpa Posisi | GATv2 vs Complete Graph | +0,0258 | +0,0211 s.d. +0,0314 | 0,000 | Ya |
| F=14 Tanpa Posisi | GATv2 vs Random Recv | +0,0294 | +0,0245 s.d. +0,0350 | 0,000 | Ya |
| F=14 Tanpa Posisi | GATv2 vs MLP + TeamMean | +0,0371 | +0,0312 s.d. +0,0430 | 0,000 | Ya |

![Perbandingan Utama dan Kurva Validasi](outputs/hasil_01_perbandingan_utama_dan_kurva.png)

## Uji Ablasi, Breakdown, dan Team-Based Split

- Uji ablasi pada skenario F=14 menunjukkan bahwa menghapus atribut busur menurunkan Macro-F1 dari 0,8655 menjadi 0,8570, kedalaman 2 lapisan mengungguli 1 lapisan sebesar 0,8655 berbanding 0,8560 serta setara 3 lapisan sebesar 0,8653, dan GATv2 mengungguli GraphSAGE yang memperoleh 0,8548.
- Breakdown pada F=18 memperlihatkan kinerja yang konsisten antara Liga Klub sebesar 0,8821 dan Turnamen Nasional Piala Dunia 2018 sebesar 0,8819, serta tetap unggul pada pemain terlihat sebesar 0,8833 dan pemain baru sebesar 0,8680.
- Team-Based Split mengonfirmasi kemampuan generalisasi ke tim yang belum pernah dilihat saat pelatihan dengan skor GATv2 sebesar 0,9001 berbanding Baseline MLP 0,8878 pada F=18 serta 0,8797 berbanding 0,8315 pada F=14.

## Analisis Kesalahan dan Kandidat Pemain Hibrid

![Confusion Matrix GATv2](outputs/hasil_03_confusion_matrix.png)

Kelas GK terklasifikasi tepat 100 persen dan kelas DF mencapai 95,4 persen pada F=18. Kesalahan paling sering terjadi di area transisi antara MD dengan FW sebesar 18,7 persen dan FW dengan MD sebesar 12,8 persen, serta antara MD dengan DF sebesar 6,1 persen. Penelusuran pemain uji yang tampil minimal 5 laga mengungkap kandidat pemain hibrid nyata seperti N. Sliti dan A. di Maria dari MD yang diprediksi menjadi FW, O. Etebo dari FW yang diprediksi menjadi MD karena bermain lebih dalam, serta V. Moses dan D. Laxalt dari MD yang diprediksi menjadi DF karena beroperasi di sisi sayap pertahanan.

![Studi Kasus Pemain Hibrid N. Sliti](outputs/hasil_04_studi_kasus_pemain_hibrid.png)

## Keterbatasan dan Pengembangan Lanjutan

1. Pada skenario lengkap F=18, tingginya kepadatan graf dan kuatnya fitur koordinat posisi membuat keunggulan GNN terhadap kontrol struktur belum signifikan.
2. Label posisi pada Wyscout melekat tetap pada profil pemain sehingga belum mencerminkan pergantian peran taktis antar pertandingan.
3. Pengembangan selanjutnya dapat menambahkan plot kurva train loss terhadap validation loss, metrik sentralitas dan heterophily graf, serta verifikasi penerima umpan memakai data pelacakan spasial.

## Struktur Proyek dan Cara Menjalankan

```text
football-role-classification-gnn/
├── data/               Dataset Wyscout lokal dan diabaikan oleh git
├── outputs/            Seluruh tabel CSV dan grafik PNG hasil eksperimen
├── CodeGNN.ipynb       Notebook utama pelatihan dan evaluasi
├── requirements.txt    Daftar library Python yang dibutuhkan
├── .gitignore
└── README.md
```

Langkah menjalankan ulang secara lokal:
1. Instal library yang diperlukan melalui `pip install -r requirements.txt`.
2. Letakkan seluruh berkas dataset Wyscout v5 di dalam folder `data/`.
3. Buka dan jalankan [CodeGNN.ipynb](CodeGNN.ipynb) secara berurutan dari awal hingga akhir.

## Tim Penyusun dan Sitasi

Kelompok 4 Kelas 2024-A, S1 Sains Data, FMIPA Universitas Negeri Surabaya:
- Daris Ikhwana Khoir Suhaya (Ketua)
- Kevin Febrian Widhiarta
- Bima Setia Sugiharto
- Najmu Tsaqib Arsalan

Sitasi dataset: Pappalardo, L., & Massucco, E. (2019). Soccer match event dataset. Figshare. https://doi.org/10.6084/m9.figshare.c.4415000
