"""
Demo Continual Learning sederhana: catastrophic forgetting dan EWC.

Skenario: 3 task berurutan. Setiap task memakai data yang sama tetapi urutan
fiturnya diacak dengan permutasi tetap yang berbeda (versi mini dari
"Permuted MNIST"). Model dilatih task demi task, tanpa pernah melihat lagi
data task lama.

Dua strategi dibandingkan:
  1. SGD biasa     -> model melupakan task lama (catastrophic forgetting)
  2. EWC           -> bobot penting untuk task lama "direm" agar tidak bergeser

Hanya butuh numpy. Jalankan: python continual_learning.py
"""

import sys

import numpy as np

SEED = 0
N_TASK = 3
DIM = 20            # jumlah fitur
N_CLASS = 4         # jumlah kelas
N_TRAIN = 2000      # sampel latih per task
N_TEST = 500        # sampel uji per task
HIDDEN = (100, 100)
EPOCHS = 8
BATCH = 64
LR = 0.05
MOMENTUM = 0.9
EWC_LAMBDA = 300.0    # kekuatan penalti EWC (coba --sweep untuk melihat pengaruhnya)
N_FISHER = 400        # sampel untuk menghitung Fisher information
CLIP = 5.0            # batas norma gradien


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def buat_data_dasar(rng):
    """Empat gugus Gaussian di ruang berdimensi DIM -> soal klasifikasi 4 kelas."""
    pusat = rng.normal(0, 1.5, size=(N_CLASS, DIM))

    def sampel(n):
        y = rng.integers(0, N_CLASS, size=n)
        X = pusat[y] + rng.normal(0, 1.0, size=(n, DIM))
        return X.astype(np.float64), y

    Xtr, ytr = sampel(N_TRAIN)
    Xte, yte = sampel(N_TEST)

    # Standardisasi memakai statistik data latih. Tanpa ini pelatihan mudah meledak.
    mu, sigma = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-8
    return ((Xtr - mu) / sigma, ytr), ((Xte - mu) / sigma, yte)


def buat_task(rng):
    """Task ke-i = data dasar dengan permutasi fitur tetap. Task 0 tanpa permutasi."""
    (Xtr, ytr), (Xte, yte) = buat_data_dasar(rng)
    task = []
    for i in range(N_TASK):
        perm = np.arange(DIM) if i == 0 else rng.permutation(DIM)
        task.append({
            "Xtr": Xtr[:, perm], "ytr": ytr,
            "Xte": Xte[:, perm], "yte": yte,
        })
    return task


# --------------------------------------------------------------------------
# Model: MLP dengan backprop manual (sengaja eksplisit, supaya EWC terlihat)
# --------------------------------------------------------------------------
class MLP:
    def __init__(self, rng):
        ukuran = (DIM,) + HIDDEN + (N_CLASS,)
        self.p = {}
        for i in range(len(ukuran) - 1):
            fan_in, fan_out = ukuran[i], ukuran[i + 1]
            # Inisialisasi He, cocok untuk ReLU
            self.p[f"W{i}"] = rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))
            self.p[f"b{i}"] = np.zeros(fan_out)
        self.n_layer = len(ukuran) - 1

    def forward(self, X):
        a = X
        cache = {"a0": X}
        for i in range(self.n_layer):
            z = a @ self.p[f"W{i}"] + self.p[f"b{i}"]
            a = np.maximum(z, 0) if i < self.n_layer - 1 else z  # ReLU, layer akhir linear
            cache[f"z{i}"] = z
            cache[f"a{i + 1}"] = a
        return a, cache

    @staticmethod
    def softmax(logit):
        e = np.exp(logit - logit.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def backward(self, cache, y):
        """Gradien cross-entropy terhadap semua parameter."""
        n = len(y)
        prob = self.softmax(cache[f"a{self.n_layer}"])
        delta = prob.copy()
        delta[np.arange(n), y] -= 1.0
        delta /= n

        g = {}
        for i in reversed(range(self.n_layer)):
            a_prev = cache[f"a{i}"]
            g[f"W{i}"] = a_prev.T @ delta
            g[f"b{i}"] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.p[f"W{i}"].T) * (cache[f"z{i - 1}"] > 0)
        return g

    def akurasi(self, X, y):
        logit, _ = self.forward(X)
        return float((logit.argmax(axis=1) == y).mean())


# --------------------------------------------------------------------------
# EWC: Fisher information diagonal + bobot acuan
# --------------------------------------------------------------------------
def hitung_fisher(model, X, rng):
    """
    Fisher diagonal = rata-rata kuadrat gradien log-likelihood.
    Label diambil dari sebaran prediksi model sendiri, bukan label asli.
    Nilai besar = parameter itu penting untuk task ini.
    """
    idx = rng.choice(len(X), size=min(N_FISHER, len(X)), replace=False)
    fisher = {k: np.zeros_like(v) for k, v in model.p.items()}

    for i in idx:
        x = X[i:i + 1]
        logit, cache = model.forward(x)
        prob = MLP.softmax(logit)[0]
        y_sampel = np.array([rng.choice(N_CLASS, p=prob)])
        g = model.backward(cache, y_sampel)
        for k in fisher:
            fisher[k] += g[k] ** 2

    for k in fisher:
        fisher[k] /= len(idx)

    # Normalisasi ke rentang [0, 1] supaya nilai EWC_LAMBDA tidak perlu
    # disetel ulang setiap kali arsitektur atau data berubah.
    puncak = max(f.max() for f in fisher.values())
    if puncak > 0:
        for k in fisher:
            fisher[k] /= puncak
    return fisher


# --------------------------------------------------------------------------
# Pelatihan
# --------------------------------------------------------------------------
def latih_task(model, X, y, rng, fisher_list, anchor_list):
    """Latih satu task. Kalau fisher_list tidak kosong, penalti EWC ikut dipakai."""
    kecepatan = {k: np.zeros_like(v) for k, v in model.p.items()}

    for _ in range(EPOCHS):
        urutan = rng.permutation(len(X))
        for awal in range(0, len(X), BATCH):
            batch = urutan[awal:awal + BATCH]
            _, cache = model.forward(X[batch])
            g = model.backward(cache, y[batch])

            # Penalti EWC: tarik parameter kembali ke nilai lamanya,
            # sekuat tingkat kepentingannya pada task-task sebelumnya.
            for fisher, anchor in zip(fisher_list, anchor_list):
                for k in g:
                    g[k] += EWC_LAMBDA * fisher[k] * (model.p[k] - anchor[k])

            # Clipping: menjaga pelatihan tetap stabil saat EWC_LAMBDA besar.
            norma = np.sqrt(sum(float((v ** 2).sum()) for v in g.values()))
            if norma > CLIP:
                skala = CLIP / norma
                for k in g:
                    g[k] *= skala

            for k in model.p:
                kecepatan[k] = MOMENTUM * kecepatan[k] - LR * g[k]
                model.p[k] += kecepatan[k]


def jalankan(pakai_ewc, task, seed):
    rng = np.random.default_rng(seed)
    model = MLP(rng)
    fisher_list, anchor_list = [], []
    riwayat = []

    for t in range(N_TASK):
        latih_task(model, task[t]["Xtr"], task[t]["ytr"], rng, fisher_list, anchor_list)

        if pakai_ewc:
            fisher_list.append(hitung_fisher(model, task[t]["Xtr"], rng))
            anchor_list.append({k: v.copy() for k, v in model.p.items()})

        # Uji ulang semua task yang pernah dipelajari
        riwayat.append([model.akurasi(task[i]["Xte"], task[i]["yte"]) for i in range(t + 1)])

    return riwayat


# --------------------------------------------------------------------------
# Laporan
# --------------------------------------------------------------------------
def cetak(judul, riwayat):
    print(f"\n{judul}")
    print("-" * len(judul))
    for t, akurasi in enumerate(riwayat):
        baris = "  ".join(f"T{i + 1}={a:.2f}" for i, a in enumerate(akurasi))
        print(f"  setelah belajar Task {t + 1}:  {baris}")

    akhir = riwayat[-1]
    print(f"  rata-rata akurasi akhir: {np.mean(akhir):.3f}")
    if len(akhir) > 1:
        lupa = np.mean([riwayat[i][i] - akhir[i] for i in range(len(akhir) - 1)])
        print(f"  rata-rata forgetting:    {lupa:.3f}  (makin kecil makin baik)")


def sweep(task):
    """Tunjukkan trade-off stability vs plasticity untuk beberapa nilai lambda."""
    global EWC_LAMBDA
    print("\nPengaruh EWC_LAMBDA (akurasi tiap task setelah semua task dipelajari)")
    print("-" * 68)
    dasar = jalankan(False, task, SEED)
    print(f"  SGD biasa  : rata-rata={np.mean(dasar[-1]):.3f}   "
          + "  ".join(f"T{i + 1}={a:.2f}" for i, a in enumerate(dasar[-1])))

    simpan = EWC_LAMBDA
    for lam in (10, 100, 300, 1000, 3000):
        EWC_LAMBDA = float(lam)
        r = jalankan(True, task, SEED)
        print(f"  lambda={lam:<5}: rata-rata={np.mean(r[-1]):.3f}   "
              + "  ".join(f"T{i + 1}={a:.2f}" for i, a in enumerate(r[-1])))
    EWC_LAMBDA = simpan

    print("\n  Lambda kecil -> bebas belajar task baru, tapi cepat lupa (plasticity).")
    print("  Lambda besar -> ingatan lama terjaga, tapi task baru sulit masuk (stability).")


def main():
    task = buat_task(np.random.default_rng(SEED))

    print(f"{N_TASK} task berurutan, masing-masing permutasi fitur yang berbeda.")
    print(f"Model: MLP {DIM}-{'-'.join(map(str, HIDDEN))}-{N_CLASS}, data task lama tidak pernah diulang.")

    if "--sweep" in sys.argv:
        sweep(task)
        return

    cetak("Strategi 1 - SGD biasa", jalankan(False, task, SEED))
    cetak(f"Strategi 2 - EWC (lambda={EWC_LAMBDA:g})", jalankan(True, task, SEED))

    print("\nBaca kolom T1 dari atas ke bawah: itulah seberapa cepat task pertama dilupakan.")
    print("Jalankan dengan --sweep untuk melihat pengaruh besarnya lambda.")


if __name__ == "__main__":
    main()
