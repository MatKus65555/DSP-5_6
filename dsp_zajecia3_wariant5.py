"""
Cyfrowe przetwarzanie sygnałów, zajęcia 3: filtry FIR, IIR i adaptacyjny LMS.
Wariant 5:
    FIR: b = {0.5, 0.3, 0.1}
    IIR: b = {0.3, 0.4, 0.3}, a = {1, -0.4, 0.2}
    LMS: mu = 0.05, M = 4

Wszystkie trzy filtry dostają ten sam sygnał: sinus 5 Hz (amplituda 1)
+ biały szum gaussowski (sigma = 0.5), fs = 1000 Hz, 1 s.

Ocena odszumiania:
    MSE = średnia z (y[n] - s[n])^2 względem czystego sinusa,
    SNR = 10*log10(P_s / MSE).
Dla FIR/IIR dodatkowo sinus i szum są filtrowane osobno (superpozycja),
co pokazuje, ile szumu usunięto niezależnie od zmiany amplitudy sinusa.

Uruchomienie:  python dsp_zajecia3_wariant5.py
Wymagane: numpy, scipy, matplotlib
"""


# ============================================================================
# 0. Sygnał testowy, metryki i funkcje pomocnicze
# ============================================================================
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter, freqz, tf2zpk, group_delay, welch

# --- styl wykresów: każdy filtr ma stały kolor na wszystkich wykresach ---
plt.rcParams.update({
    "figure.figsize": (10, 4),
    "axes.grid": True,
    "grid.color": "#e7e7e7",
    "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.5,
    "legend.frameon": False,
})
COL = {"noisy": "#b5b5b5", "clean": "#2b2b2b",
       "FIR": "#257de0", "IIR": "#f47230", "LMS": "#00b894"}

# --- sygnał testowy (wspólny dla wszystkich filtrów) ---
np.random.seed(42)            # powtarzalność wyników
fs = 1000                     # częstotliwość próbkowania [Hz]
N = 1000                      # liczba próbek (1 s)
t = np.arange(N) / fs         # krok dokładnie 1/fs (linspace(0, 1, fs) daje krok 1/999)
f0 = 5                        # częstotliwość sinusa [Hz]
sigma = 0.5                   # odchylenie standardowe szumu

s = np.sin(2 * np.pi * f0 * t)          # sygnał czysty (użyteczny)
noise = sigma * np.random.randn(N)      # szum biały
x = s + noise                           # sygnał zaszumiony = wejście wszystkich filtrów

# Metryki liczę od próbki 200 (0.2 s), żeby LMS zdążył się zbiec.
# Dla FIR/IIR (stan przejściowy trwa kilka próbek) nie ma to znaczenia.
ev = slice(200, None)

def mse(y, ref=s):
    # Błąd średniokwadratowy względem czystego sinusa (w oknie ev).
    return np.mean((y[ev] - ref[ev]) ** 2)

def snr_db(sig, err):
    # SNR = 10*log10(P_sygnału / P_błędu) w oknie ev.
    return 10 * np.log10(np.mean(sig[ev] ** 2) / np.mean(err[ev] ** 2))

def plot_time(y, name, title):
    # Sygnał zaszumiony, czysty i po filtracji na jednym wykresie.
    plt.figure()
    plt.plot(t, x, color=COL["noisy"], lw=1, label="Sygnał zaszumiony x[n]")
    plt.plot(t, s, color=COL["clean"], lw=1.2, ls="--", label="Sygnał czysty s[n]")
    plt.plot(t, y, color=COL[name], lw=2, label=f"Po filtracji ({name})")
    plt.title(title)
    plt.xlabel("Czas [s]")
    plt.ylabel("Amplituda")
    plt.xlim(0, 1)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    plt.tight_layout()
    plt.show()

def plot_freq(b, a, name, title):
    # Charakterystyka amplitudowa [dB] i fazowa, z zaznaczonym f0 = 5 Hz.
    f, H = freqz(b, a, worN=2048, fs=fs)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(f, 20 * np.log10(np.maximum(np.abs(H), 1e-6)), color=COL[name])
    ax1.set_ylim(-40, 5)
    ax1.set_ylabel("|H(f)| [dB]")
    ax1.set_title(title)
    ax2.plot(f, np.degrees(np.unwrap(np.angle(H))), color=COL[name])
    ax2.set_ylabel("Faza [°]")
    ax2.set_xlabel("Częstotliwość [Hz]")
    for ax in (ax1, ax2):
        ax.axvline(f0, color=COL["clean"], ls=":", lw=1)
    ax1.annotate(f"f0 = {f0} Hz", xy=(f0, -38), xytext=(f0 + 8, -38), fontsize=9)
    ax2.set_xlim(0, fs / 2)
    plt.tight_layout()
    plt.show()

def describe(b, a):
    # Najważniejsze liczby filtra liniowego: wzmocnienia, opóźnienie, wpływ na szum.
    _, H = freqz(b, a, worN=[0, f0, fs / 2], fs=fs)
    _, gd = group_delay((b, a), w=[f0], fs=fs)
    h = lfilter(b, a, np.r_[1.0, np.zeros(499)])   # odpowiedź impulsowa
    g_noise = np.sum(h ** 2)                        # ile razy zmienia się moc szumu białego
    ys, yn = lfilter(b, a, s), lfilter(b, a, noise) # superpozycja: sinus i szum osobno
    fg, Hg = freqz(b, a, worN=4096, fs=fs)
    f3 = fg[np.argmax(np.abs(Hg) < np.abs(Hg[0]) / np.sqrt(2))]   # pierwszy spadek o 3 dB względem 0 Hz
    print(f"|H| dla 0 Hz: {abs(H[0]):.3f},  dla f0 = {f0} Hz: {abs(H[1]):.3f},  dla fs/2: {abs(H[2]):.3f}")
    print(f"Częstotliwość graniczna -3 dB (względem 0 Hz): ok. {f3:.0f} Hz")
    print(f"Faza dla f0: {np.angle(H[1], deg=True):.2f}°,  opóźnienie grupowe dla f0: {gd[0]:.2f} próbki")
    print(f"Wzmocnienie mocy szumu białego  sum(h^2) = {g_noise:.3f}")
    print(f"Teoretyczna poprawa SNR  |H(f0)|^2 / sum(h^2) = {10*np.log10(abs(H[1])**2 / g_noise):+.2f} dB")
    print(f"SNR na wejściu: {snr_db(s, noise):.2f} dB  ->  SNR na wyjściu (sinus vs szum po filtrze): {snr_db(ys, yn):.2f} dB")
    print(f"MSE względem czystego sinusa: {mse(lfilter(b, a, x)):.4f}  (na wejściu: {mse(x):.4f})")

print(f"SNR wejściowy: {snr_db(s, noise):.2f} dB,   MSE wejściowy: {mse(x):.4f}")


# ============================================================================
# 1. Filtr FIR, b = {0.5, 0.3, 0.1}
#    y[n] = 0.5 x[n] + 0.3 x[n-1] + 0.1 x[n-2]
# ============================================================================
def fir_filter(x, b):
    # Filtr FIR: y[n] = sum_k b[k] * x[n-k], zerowe warunki początkowe.
    b = np.asarray(b, dtype=float)
    M = len(b)
    xp = np.concatenate([np.zeros(M - 1), x])   # zera "z przeszłości"
    y = np.zeros(len(x))
    for n in range(len(x)):
        # xp[n:n+M] = [x[n-M+1], ..., x[n]] -> odwracamy, żeby b[0] mnożyło x[n]
        y[n] = np.dot(b, xp[n:n + M][::-1])
    return y

b_fir = [0.5, 0.3, 0.1]
y_fir = fir_filter(x, b_fir)

print("Zgodność z scipy.signal.lfilter:", np.allclose(y_fir, lfilter(b_fir, [1], x)))
plot_time(y_fir, "FIR", "Filtr FIR, b = {0.5, 0.3, 0.1}")

describe(b_fir, [1])
plot_freq(b_fir, [1], "FIR", "Charakterystyka częstotliwościowa filtra FIR")


# ============================================================================
# 2. Filtr IIR, b = {0.3, 0.4, 0.3}, a = {1, -0.4, 0.2}
#    y[n] = 0.3 x[n] + 0.4 x[n-1] + 0.3 x[n-2] + 0.4 y[n-1] - 0.2 y[n-2]
# ============================================================================
def iir_filter(x, b, a):
    # Filtr IIR (postać bezpośrednia I):
    # y[n] = sum_k b[k] x[n-k] - sum_{k>=1} a[k] y[n-k], zerowe warunki początkowe.
    b = np.asarray(b, dtype=float) / a[0]    # normalizacja, gdyby a[0] != 1
    a = np.asarray(a, dtype=float) / a[0]
    M, Na = len(b), len(a)
    xp = np.concatenate([np.zeros(M - 1), x])
    yp = np.zeros(Na - 1 + len(x))           # yp[Na-1+n] = y[n], na początku zera
    for n in range(len(x)):
        ff = np.dot(b, xp[n:n + M][::-1])              # część nierekursywna (b)
        fb = np.dot(a[1:], yp[n:n + Na - 1][::-1])     # sprzężenie zwrotne (a)
        yp[Na - 1 + n] = ff - fb
    return yp[Na - 1:]

b_iir = [0.3, 0.4, 0.3]
a_iir = [1, -0.4, 0.2]
y_iir = iir_filter(x, b_iir, a_iir)

print("Zgodność z scipy.signal.lfilter:", np.allclose(y_iir, lfilter(b_iir, a_iir, x)))
plot_time(y_iir, "IIR", "Filtr IIR, b = {0.3, 0.4, 0.3}, a = {1, -0.4, 0.2}")

# Zera i bieguny -> stabilność (wszystkie bieguny muszą leżeć wewnątrz okręgu jednostkowego)
z, p, k = tf2zpk(b_iir, a_iir)
for name, roots in (("Zera", z), ("Bieguny", p)):
    for r in roots:
        print(f"{name:8s} {r.real:+.3f}{r.imag:+.3f}j   |r| = {abs(r):.3f},  "
              f"kąt odpowiada f = {abs(np.angle(r)) / (2 * np.pi) * fs:.1f} Hz")
print("Filtr stabilny:", bool(np.all(np.abs(p) < 1)))

fig, ax = plt.subplots(figsize=(5, 5))
th = np.linspace(0, 2 * np.pi, 400)
ax.plot(np.cos(th), np.sin(th), color="#c2c2c2", lw=1)
ax.plot(z.real, z.imag, "o", ms=10, mfc="none", mec=COL["IIR"], mew=2, label="zera")
ax.plot(p.real, p.imag, "x", ms=10, color=COL["IIR"], mew=2, label="bieguny")
ax.axhline(0, color="#c2c2c2", lw=0.8)
ax.axvline(0, color="#c2c2c2", lw=0.8)
ax.set_aspect("equal")
ax.set_xlim(-1.3, 1.3)
ax.set_ylim(-1.3, 1.3)
ax.set_xlabel("Re{z}")
ax.set_ylabel("Im{z}")
ax.set_title("Zera i bieguny filtra IIR")
ax.legend(loc="upper right")
plt.show()

describe(b_iir, a_iir)
plot_freq(b_iir, a_iir, "IIR", "Charakterystyka częstotliwościowa filtra IIR")


# ============================================================================
# 3. Adaptacyjny filtr LMS, mu = 0.05, M = 4
#    y[n] = w^T x[n],  e[n] = d[n] - y[n],  w[n+1] = w[n] + mu e[n] x[n]
#    x[n] = [x[n], x[n-1], x[n-2], x[n-3]],  d[n] = czysty sinus (jak w instrukcji)
# ============================================================================
def lms_filter(x, d, mu, num_taps):
    # Adaptacyjny filtr LMS. Zwraca wyjście y, błąd e i historię wag W (n_samples x num_taps).
    n_samples = len(x)
    w = np.zeros(num_taps)
    y = np.zeros(n_samples)
    e = np.zeros(n_samples)
    W = np.zeros((n_samples, num_taps))
    xp = np.concatenate([np.zeros(num_taps - 1), x])
    for i in range(n_samples):
        x_vec = xp[i:i + num_taps][::-1]     # [x[i], x[i-1], ..., x[i-M+1]]
        y[i] = np.dot(w, x_vec)
        e[i] = d[i] - y[i]
        w = w + mu * e[i] * x_vec
        W[i] = w
    return y, e, W

mu = 0.05
M_lms = 4

# Macierz korelacji wejścia i warunek stabilności
X = np.lib.stride_tricks.sliding_window_view(x, M_lms)[:, ::-1]   # wiersze = x[n] dla n >= M-1
R = X.T @ X / len(X)
lam_max = np.linalg.eigvalsh(R).max()
print(f"lambda_max = {lam_max:.3f}  ->  mu_max = 2/lambda_max = {2 / lam_max:.3f};  "
      f"mu = {mu} -> {'stabilny' if 0 < mu < 2 / lam_max else 'NIESTABILNY'}")

# Rozwiązanie Wienera (punkt odniesienia)
p_vec = X.T @ s[M_lms - 1:] / len(X)
w_opt = np.linalg.solve(R, p_vec)
J_min = np.mean(s[M_lms - 1:] ** 2) - p_vec @ w_opt

y_lms, e_lms, W_lms = lms_filter(x, s, mu, M_lms)
print("Wagi LMS na końcu: ", np.round(W_lms[-1], 3))
print("Średnie wagi LMS (n >= 200):", np.round(W_lms[ev].mean(axis=0), 3))
print("Wagi Wienera:      ", np.round(w_opt, 3), f"  (MSE Wienera = {J_min:.4f})")
print(f"MSE LMS (n >= 200): {mse(y_lms):.4f},   SNR: {snr_db(s, y_lms - s):.2f} dB")

plot_time(y_lms, "LMS", "Adaptacyjny filtr LMS, µ = 0.05, M = 4")

# Krzywa uczenia i trajektorie wag
L = 25
e2_smooth = np.convolve(e_lms ** 2, np.ones(L) / L)[:N]   # przyczynowa średnia krocząca

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.semilogy(t, e2_smooth, color=COL["LMS"], label=f"e²[n], średnia z {L} próbek")
ax1.axhline(sigma ** 2, color=COL["noisy"], ls="--", lw=1.2, label=f"moc szumu na wejściu σ² = {sigma**2}")
ax1.axhline(J_min, color=COL["clean"], ls=":", lw=1.2, label=f"MSE filtru Wienera ≈ {J_min:.3f}")
ax1.set_ylabel("e²[n]")
ax1.set_ylim(5e-3, 0.6)
ax1.set_title("Krzywa uczenia LMS")
ax1.legend(loc="lower right", ncol=3, fontsize=9)

shades = ["#9be3d3", "#4fcdb2", "#00a383", "#006e58"]   # jeden odcień, od jasnego do ciemnego
for k in range(M_lms):
    ax2.plot(t, W_lms[:, k], color=shades[k], lw=1.2, label=f"w{k}")
ax2.axhline(w_opt.mean(), color=COL["clean"], ls=":", lw=1.2, label=f"Wiener ≈ {w_opt.mean():.2f}")
ax2.set_ylabel("Wartość wagi")
ax2.set_xlabel("Czas [s]")
ax2.set_title("Trajektorie wag w[n]")
ax2.set_ylim(-0.02, 0.45)
ax2.legend(loc="upper right", ncol=5)
ax2.set_xlim(0, 1)
plt.tight_layout()
plt.show()


# ============================================================================
# 4. Porównanie trzech filtrów
# ============================================================================
g_iir = abs(freqz(b_iir, a_iir, worN=[f0], fs=fs)[1][0])     # |H(f0)| filtra IIR
y_iir_norm = lfilter(np.array(b_iir) / g_iir, a_iir, x)

results = {
    "Wejście (bez filtra)": x,
    "FIR": y_fir,
    "IIR": y_iir,
    "LMS": y_lms,
    "IIR, b/|H(f0)|": y_iir_norm,
}
snr_in = snr_db(s, x - s)
print(f"{'Sygnał':<22}{'MSE':>9}{'SNR [dB]':>11}{'zmiana [dB]':>14}")
print("-" * 56)
for name, y in results.items():
    snr = snr_db(s, y - s)
    print(f"{name:<22}{mse(y):>9.4f}{snr:>11.2f}{snr - snr_in:>+14.2f}")

# Zbliżenie: dwa okresy sinusa, każdy filtr na osobnym panelu
zoom = (t >= 0.4) & (t <= 0.8)
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, sharey=True)
for ax, (name, y) in zip(axes, (("FIR", y_fir), ("IIR", y_iir), ("LMS", y_lms))):
    ax.plot(t[zoom], x[zoom], color=COL["noisy"], lw=1, label="zaszumiony")
    ax.plot(t[zoom], s[zoom], color=COL["clean"], lw=1.2, ls="--", label="czysty")
    ax.plot(t[zoom], y[zoom], color=COL[name], lw=2, label=name)
    ax.set_title(f"{name}:  MSE = {mse(y):.3f}", loc="left", fontsize=10)
    ax.set_ylabel("Amplituda")
    ax.legend(loc="upper right", ncol=3)
axes[-1].set_xlabel("Czas [s]")
plt.tight_layout()
plt.show()

# Widmowa gęstość mocy (Welch): gdzie w widmie filtry usuwają szum
fig, ax = plt.subplots(figsize=(10, 4.5))
for name, y, c in (("zaszumiony", x, COL["noisy"]), ("FIR", y_fir, COL["FIR"]),
                   ("IIR", y_iir, COL["IIR"]), ("LMS", y_lms, COL["LMS"])):
    f, P = welch(y[ev], fs=fs, nperseg=256)
    ax.plot(f, 10 * np.log10(P), color=c, lw=2 if name != "zaszumiony" else 1.5, label=name)
ax.axvline(f0, color=COL["clean"], ls=":", lw=1)
ax.set_xlim(0, fs / 2)
ax.set_xlabel("Częstotliwość [Hz]")
ax.set_ylabel("PSD [dB/Hz]")
ax.set_title("Widmowa gęstość mocy sygnału przed i po filtracji")
ax.legend(loc="upper right", ncol=4)
plt.tight_layout()
plt.show()


# ============================================================================
# 5. Wnioski
# ============================================================================
#
# 1. Ranking według MSE względem czystego sinusa (SNR wejściowy 3.1 dB):
#    LMS 0.050 (+7.0 dB), FIR 0.091 (+4.3 dB), IIR 0.176 (+1.5 dB).
#
# 2. FIR i IIR o zadanych współczynnikach to słabe filtry dolnoprzepustowe.
#    Granica -3 dB wypada przy ok. 190 Hz (FIR) i 182 Hz (IIR), a sygnał ma
#    tylko 5 Hz, więc przechodzi ok. 40% pasma szumu i poprawa SNR to tylko
#    ok. 4 dB. Filtr z granicą ok. 10 Hz zostawiłby ok. 10/500 = 2% mocy szumu
#    (ok. +17 dB), ale wymagałby wielu współczynników FIR (firwin) albo IIR
#    wyższego rzędu (butter).
#
# 3. FIR: wzmocnienie dla 5 Hz 0.90, moc szumu x0.35, czyli teoretycznie
#    +3.6 dB (zmierzone 3.09 -> 6.71 dB). Brak symetrii współczynników oznacza
#    fazę nieliniową, ale opóźnienie dla 5 Hz to tylko 0.56 próbki.
#
# 4. IIR: bieguny 0.2 +/- 0.4j, |p| = 0.447 < 1, więc filtr jest stabilny.
#    Zera leżą na okręgu jednostkowym, co daje zero transmisji przy ok. 366 Hz.
#    Sam szum tłumi lepiej niż FIR (+4.3 dB wobec +3.6 dB), ale wzmacnia
#    sinusa 1.25 razy, co psuje MSE. Po podzieleniu b przez 1.25 MSE wynosi
#    ok. 0.091, czyli tyle co FIR. Filtr do odszumiania powinien mieć
#    wzmocnienie 1 w paśmie sygnału.
#
# 5. LMS: lambda_max ok. 2.22, więc mu_max ok. 0.90 i mu = 0.05 daje stabilność
#    z dużym zapasem. Zbiega w ok. 50 próbek. Wagi wahają się wokół rozwiązania
#    Wienera ok. 0.22 (filtr działa jak 4-próbkowa średnia krocząca razy ok. 0.9).
#    Większe mu oznacza szybszą zbieżność, ale większe wahania wag.
#    UWAGA: LMS korzysta tu z czystego sinusa jako d[n], którego w praktyce nie
#    ma. Realnie stosuje się np. ANC (osobny sygnał referencyjny szumu) albo ALE
#    (d[n] = x[n], wejście x[n - delta]), więc porównanie jest dla LMS korzystne.
