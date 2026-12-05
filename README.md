# Continual Learning: Catastrophic Forgetting dan EWC

Demo minimal tentang persoalan inti *continual learning*: apa yang terjadi pada
jaringan saraf ketika ia mempelajari beberapa task secara berurutan tanpa pernah
melihat lagi data task sebelumnya, dan bagaimana **Elastic Weight Consolidation
(EWC)** meredam kerusakannya.

Ditulis murni dengan NumPy — tanpa PyTorch, tanpa unduhan dataset — supaya
seluruh mekanismenya terlihat telanjang dan bisa dijalankan di mana saja.

## Persoalan

Jaringan saraf yang dilatih berurutan pada beberapa task akan melupakan task
lama secara drastis begitu task baru masuk. Fenomena ini disebut
*catastrophic forgetting*. Penyebabnya sederhana: tidak ada yang menghalangi
gradien task baru menimpa bobot yang selama ini menyangga task lama.

## Skenario

Tiga task berurutan, masing-masing memakai data yang sama tetapi dengan
permutasi urutan fitur yang berbeda — versi mini dari *Permuted MNIST*.

| Komponen | Nilai |
|---|---|
| Data | 4 gugus Gaussian, 20 dimensi, 2000 sampel latih per task |
| Model | MLP `20-100-100-4`, ReLU, backprop manual |
| Optimizer | SGD + momentum, gradient clipping |
| Aturan main | Data task lama tidak pernah diulang |

## Menjalankan

```bash
python continual_learning.py
```

Tidak ada dependensi selain NumPy:

```bash
pip install numpy
```

## Hasil

```
Strategi 1 - SGD biasa
  setelah belajar Task 1:  T1=1.00
  setelah belajar Task 2:  T1=0.25  T2=1.00
  setelah belajar Task 3:  T1=0.23  T2=0.33  T3=1.00
  rata-rata akurasi akhir: 0.519
  rata-rata forgetting:    0.721

Strategi 2 - EWC (lambda=300)
  setelah belajar Task 1:  T1=1.00
  setelah belajar Task 2:  T1=0.91  T2=0.97
  setelah belajar Task 3:  T1=0.85  T2=0.90  T3=0.96
  rata-rata akurasi akhir: 0.903
  rata-rata forgetting:    0.113
```

Baca kolom `T1` dari atas ke bawah pada strategi pertama: `1.00 → 0.25 → 0.23`.
Task pertama dikuasai sempurna, lalu runtuh ke level tebakan acak (0.25 untuk
empat kelas) begitu task kedua dipelajari. EWC menahannya di 0.85.

## Cara kerja EWC

Setelah sebuah task selesai dipelajari, hitung **Fisher information** diagonal —
rata-rata kuadrat gradien log-likelihood, yang mengukur seberapa sensitif
performa task itu terhadap setiap parameter. Parameter dengan Fisher tinggi
berarti penting; menggesernya akan merusak task tersebut.

Saat melatih task berikutnya, tambahkan penalti kuadratik yang menarik setiap
parameter kembali ke nilai lamanya, sekuat tingkat kepentingannya:

$$L_{\text{total}} = L_{\text{baru}} + \frac{\lambda}{2} \sum_i F_i (\theta_i - \theta_i^*)^2$$

Parameter yang tidak penting tetap bebas bergerak untuk mempelajari hal baru.
Di dalam kode, seluruh gagasan itu muat dalam tiga baris pada `latih_task`:

```python
for fisher, anchor in zip(fisher_list, anchor_list):
    for k in g:
        g[k] += EWC_LAMBDA * fisher[k] * (model.p[k] - anchor[k])
```

## Trade-off stability vs plasticity

```bash
python continual_learning.py --sweep
```

| `EWC_LAMBDA` | Rata-rata akhir | T1 | T3 |
|---:|---:|---:|---:|
| 0 (SGD) | 0.519 | 0.23 | 1.00 |
| 10 | 0.882 | 0.78 | 0.99 |
| 300 | **0.903** | 0.85 | 0.96 |
| 3000 | 0.663 | 1.00 | 0.27 |

Lambda kecil membuat model bebas menyerap task baru tetapi cepat lupa
(*plasticity*). Lambda besar menjaga ingatan lama nyaris sempurna tetapi
menutup pintu bagi task baru (*stability*). Mencari titik tengah inilah inti
riset di bidang ini.

## Struktur berkas

```
.
├── continual_learning.py   # seluruh implementasi
└── README.md
```

Parameter eksperimen berada di bagian atas `continual_learning.py` sebagai
konstanta — jumlah task, dimensi data, arsitektur, laju belajar, dan `EWC_LAMBDA`.

## Arah pengembangan

- [ ] Ganti data sintetis dengan MNIST sungguhan
- [ ] Tambahkan baseline pembanding: *replay buffer* dan *Learning without Forgetting*
- [ ] Pindah ke PyTorch agar bisa memanfaatkan GPU
- [ ] Uji skenario *class-incremental*, bukan hanya permutasi fitur

## Referensi

Kirkpatrick et al., *Overcoming catastrophic forgetting in neural networks*,
PNAS 114(13), 2017. [arXiv:1612.00796](https://arxiv.org/abs/1612.00796)