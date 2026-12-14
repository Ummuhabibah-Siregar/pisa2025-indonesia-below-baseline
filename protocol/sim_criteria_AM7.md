# Amandemen AM7 – kriteria simulasi (dikunci sebelum simulasi dijalankan, 4 Desember 2026)

Alasan: waktu komputasi. Satu replikasi (5 PV × 5 imputasi, 4 prosedur, 32 replikasi Fay) ±31 detik pada 2 inti.
300 replikasi × 4 skenario dengan 5 PV × 10 imputasi tidak layak (> 10 jam).

Rancangan yang dijalankan:
- 4 skenario (S1 null; S2 heterogenitas ESCS antarambang; S3 interaksi ESCS × rasa memiliki; S4 = S2 + S3 dengan data hilang 2×).
- 150 replikasi per skenario (galat Monte Carlo cakupan 95% ≈ 1,8 poin persentase).
- Sampel: 64 sekolah × 40 siswa (2.560 siswa), peluang terpilih tidak sama, 32 pasangan strata semu, 32 replikasi Fay (k = 0,5).
- PV: 5, dibangkitkan dari model kondisioning efek utama tanpa interaksi (meniru latent regression PISA).
- Imputasi: 5 per PV; PMM 10 siklus; SMC-FCS 15 siklus.
- Prosedur: data lengkap (patokan), kasus lengkap, v1.3.0 (PMM dengan rata-rata PV, bersilang, rumus lama), v2.0.0 (PMM bersarang untuk model ambang; SMC-FCS bersarang untuk RQ4; ditambah PMM untuk RQ4 sebagai pembanding).

Nilai sebenarnya: koefisien populasi (4.000 sekolah × 40 siswa = 160.000) dari model analisis yang sama pada skor laten tanpa data hilang.
Karena PV dibangkitkan tanpa interaksi dan tanpa heteroskedastisitas, prosedur data lengkap pun dapat bias terhadap nilai sebenarnya.
Oleh karena itu kinerja imputasi dinilai **relatif terhadap patokan data lengkap**.

Kriteria kelulusan prosedur v2.0.0 (dikunci sekarang):
1. Bias: |rata-rata estimasi v2.0.0 − rata-rata estimasi data lengkap| ≤ 10% × |nilai sebenarnya| untuk ESCS di tiga ambang, kontras ESCS 1b − Level 2, dan interaksi RQ4 (SMC-FCS).
   Untuk parameter dengan |nilai sebenarnya| < 0,05, batas absolutnya 0,02.
2. Cakupan: cakupan IK 95% v2.0.0 tidak lebih dari 3 poin persentase di bawah cakupan data lengkap, dan ≥ 90%.
3. Kesalahan tipe I (S1): uji Wald gabungan 7 kontras (= nilai sebenarnya) menolak pada ≤ 8,6% replikasi (0,05 + 2 MCSE).
4. Bila kriteria gagal: prosedur ditinjau sebelum analisis utama (aturan SAP B4.3).

## Revisi AM7a (sebelum simulasi dijalankan ulang, 4 Desember 2026, ±19.30 WIB)

Run pertama dihentikan setelah 80 replikasi karena cek kalibrasi menunjukkan desain sampel simulasi keliru:
sekolah diambil tanpa stratifikasi lalu dipasangkan buatan, sehingga BRR tidak sesuai desain (rasio SE/SD empiris 0,74 untuk proporsi).
Perbaikan: desain berstrata seperti PISA (32 strata eksplisit menurut ukuran, 2 sekolah PPS per stratum, pasangan BRR = stratum).
Cek ulang: rasio SE BRR / SD empiris = 0,99 untuk proporsi dan 0,99 untuk koefisien logit (200 sampel). Semua hasil run pertama dibuang.

PV dibangkitkan dengan reliabilitas ±0,86 (tau = 0,40 SD), mendekati domain minor PISA.
PV dengan model kondisioning linear efek utama menghasilkan galat baku konservatif untuk semua prosedur (rasio ±1,3, termasuk data lengkap);
ini sifat PV, bukan prosedur imputasi. Karena itu ditambahkan kriteria berpasangan yang tidak terpengaruh PV:

5. Kalibrasi komponen imputasi: rasio = rata-rata (SE²_v2.0 − SE²_data lengkap) / Var(estimasi v2.0 − estimasi data lengkap), dihitung berpasangan dalam replikasi yang sama,
   harus 0,8–1,5 untuk ESCS di tiga ambang, kontras ESCS, dan interaksi RQ4 (SMC-FCS). Rasio < 0,8 berarti rumus meremehkan ketidakpastian imputasi.

## AM8 (sebelum simulasi ulang, 4 Desember 2026, ±22.00 WIB)

Keputusan penulis setelah gerbang G3 lolos sebagian: pilihan A. Model ambang (RQ1–RQ3) memakai SMC-FCS dengan model fokus
logit multinomial atas 4 kategori kemahiran PV ke-j (koefisien berbeda untuk tiap kategori), prediktor = prediktor analisis + log bobot.
PMM dipertahankan sebagai sensitivitas. Simulasi ulang memakai replikasi yang identik (sampel, PV, dan data hilang sama, seed sama),
sehingga patokan data lengkap, kasus lengkap, dan v1.3.0 diambil dari run AM7a. Prosedur baru: 5 PV × 5 imputasi, 15 siklus.
Kriteria kelulusan sama persis dengan AM7/AM7a (kriteria 1–3; kriteria 5 dilaporkan dengan IK bootstrap).

## Hasil AM8 (dicatat 4 Desember 2026, ±23.15 WIB)

Run AM8 dihentikan setelah 193 replikasi (±48 per skenario) karena kegagalan kriteria sudah pasti:
SMC-FCS multinomial membesar-besarkan perbedaan antarambang ketika efek sebenarnya homogen
(S1: ESCS ambang 1b −0,024, MCSE 0,004, z = −6,7; S3: −0,028, z = −9,0), sedangkan di S2/S4 tanpa bias.
Prototipe eksploratif (bukan uji gerbang) SMC-FCS lokasi-skala pada PV kontinu, 12 replikasi per skenario:
bias serupa di S1/S3 (−0,023) dan koreksi berlebih di S4 (−0,022). PMM: tanpa bias di S1/S3, melemahkan di S2/S4 (+0,016 sampai +0,026).
Keputusan menunggu penulis.

## AM9 (keputusan penulis, 5 Desember 2026, ±01.45 WIB; sebelum analisis utama v2.0.0)

RQ1–RQ3 (model ordinal dan tiga model ambang): analisis utama memakai imputasi PMM bersarang (rancangan SAP B3.2).
Sensitivitas wajib: SMC-FCS dengan model fokus logit multinomial (AM8), 5 imputasi per PV.
RQ4: tetap SMC-FCS dengan model fokus PV kontinu (AM1), lolos di S1–S4.

Dasar: simulasi AM7a dan AM8. PMM tidak bias bila efek homogen (S1, S3) dan konservatif bila efek berbeda antarambang (S2, S4).
SMC-FCS multinomial tidak bias bila efek berbeda, tetapi memunculkan perbedaan palsu bila efek homogen.
Kedua prosedur mengurung (bracket) nilai sebenarnya dari dua arah.

Aturan penafsiran (dikunci sebelum hasil dilihat):
1. Klaim bahwa asosiasi ESCS berbeda antarambang hanya dibuat bila kontras ESCS 1b vs Level 2 signifikan setelah Holm pada analisis utama (PMM).
2. Besar efek dilaporkan sebagai estimasi PMM (batas bawah) dan estimasi SMC-FCS multinomial (batas atas).
3. Bila PMM tidak signifikan tetapi SMC-FCS signifikan: dilaporkan sebagai tidak konklusif, bukan sebagai temuan.
4. Bila PMM signifikan tetapi SMC-FCS tidak: dilaporkan sebagai temuan, dengan catatan kepekaan.
5. Prediktor lain mengikuti aturan yang sama.
