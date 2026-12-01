import numpy as np
from scipy.signal import butter, savgol_filter, firwin, filtfilt
from scipy.signal.windows import hann

"""
Bandpass filter
"""
def bandpass_filter(signal, fs, lowcut, highcut, order=3):
    """
    Apply bandpass filter to the input signal.

    Parameters:
    - signal: Input signal (1D numpy array).
    - fs: Sampling frequency of the signal.
    - lowcut: Lower cutoff frequency of the bandpass filter.
    - highcut: Upper cutoff frequency of the bandpass filter.
    - order: Order of the filter.

    Returns:
    - filtered_signal: Filtered signal with the same shape as the input signal.
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(order, [low, high], btype='band')
    filtered_signal = filtfilt(b, a, signal)

    return filtered_signal

# wartości
#fs = 360  # Przykładowa częstotliwość próbkowania (może być inna w Twoim przypadku)
#lowcut = 0.1  # Dolna granica pasma
#highcut = 40.0  # Górna granica pasma



"""
Bandstop filter
"""
def bandstop_filter(signal, fs, stop_band_low, stop_band_high, order=3):
    """
    Apply bandstop filter to the input signal.

    Parameters:
    - signal: Input signal (1D numpy array).
    - fs: Sampling frequency of the signal.
    - stop_band_low: Lower frequency of the stop band.
    - stop_band_high: Upper frequency of the stop band.
    - order: Order of the filter.

    Returns:
    - filtered_signal: Filtered signal with the same shape as the input signal.
    """
    nyquist = 0.5 * fs
    low = stop_band_low / nyquist
    high = stop_band_high / nyquist

    b, a = butter(order, [low, high], btype='bandstop')
    filtered_signal = filtfilt(b, a, signal)

    return filtered_signal

# Przykładowe wartości
#fs = 1000  # Przykładowa częstotliwość próbkowania (może być inna w Twoim przypadku)
#stop_band_low = 49.0  # Dolna granica pasma do zablokowania
#stop_band_high = 61.0  # Górna granica pasma do zablokowania

# Zastosowanie filtru pasmowozaporowego
#filtered_sig = bandstop_filter(sig[:, 0], fs, stop_band_low, stop_band_high)

"""
Savgol filter
"""
def savitzky_golay_filter(signal, window_length, polyorder):
    """
    Apply Savitzky-Golay filter to the input signal.

    Parameters:
    - signal: Input signal (1D numpy array).
    - window_length: Length of the filter window (odd positive integer).
    - polyorder: Order of the polynomial to fit the samples.

    Returns:
    - filtered_signal: Filtered signal with the same shape as the input signal.
    """
    filtered_signal = savgol_filter(signal, window_length, polyorder)

    return filtered_signal

# Przykładowe wartości
#window_length = 15  # Długość okna filtru
#polyorder = 2  # Rząd wielomianu

# Zastosowanie filtru Savitzky'ego-Golaya
#filtered_sig = savitzky_golay_filter(sig[:, 0], window_length, polyorder)

"""
Adaptive filter LMS
"""
def adaptive_filter(signal, mu=0.01, order=4):
    """
    Apply an adaptive filter (LMS) to the input signal.

    Parameters:
    - signal: Input signal (1D numpy array).
    - mu: Learning rate (default: 0.01).
    - order: Order of the adaptive filter (default: 4).

    Returns:
    - filtered_signal: Filtered signal with the same shape as the input signal.
    """
    # Inicjalizacja wag filtru adaptacyjnego
    weights = np.zeros(order)

    # Inicjalizacja bufora sygnału
    buffer_signal = np.zeros(order)

    # Inicjalizacja bufora sygnału wyjściowego
    filtered_signal = np.zeros_like(signal)

    # Zastosowanie filtru adaptacyjnego (LMS)
    for i in range(len(signal)):
        # Aktualizacja bufora sygnału
        buffer_signal[1:] = buffer_signal[:-1]
        buffer_signal[0] = signal[i]

        # Wyjście filtru adaptacyjnego
        output = np.dot(weights, buffer_signal)

        # Obliczenie błędu
        error = signal[i] - output

        # Aktualizacja wag filtru adaptacyjnego
        weights = weights + mu * error * buffer_signal

        # Zapisanie przefiltrowanego sygnału
        filtered_signal[i] = output

    return filtered_signal

# Przykładowe wartości
#mu = 0.01  # Współczynnik uczenia
#order = 4  # Rząd filtru adaptacyjnego

# Wczytanie sygnału EKG
#file = 'nazwa_pliku'  # Zastąp nazwą pliku
#_directory = 'katalog'
#sig, _ = wfdb.rdsamp(join(_directory, file))

# Zastosowanie filtru adaptacyjnego (LMS)
#filtered_sig = adaptive_filter(sig[:, 0], mu, order)


"""
Firwin filter
"""
def firwin_filter(signal, cutoff_freq, sampling_rate, filter_type='lowpass', filter_order=100):
    """
    Apply a FIR filter to the input signal.

    Parameters:
    - signal: Input signal (1D numpy array).
    - cutoff_freq: Cutoff frequency of the filter.
    - sampling_rate: Sampling rate of the signal.
    - filter_type: Type of the filter ('lowpass', 'highpass', 'bandpass', 'bandstop').
    - filter_order: Order of the FIR filter (default: 100).

    Returns:
    - filtered_signal: Filtered signal with the same shape as the input signal.
    """
    nyquist_freq = 0.5 * sampling_rate
    normalized_cutoff_freq = cutoff_freq / nyquist_freq

    # Projektowanie FIR filter
    taps = firwin(filter_order, normalized_cutoff_freq, pass_zero=(filter_type == 'lowpass' or filter_type == 'bandpass'))

    # Zastosowanie FIR filter do sygnału
    filtered_signal = filtfilt(taps, 1.0, signal)

    return filtered_signal

# Przykładowe wartości
#cutoff_freq = 50.0  # Częstotliwość odcięcia w Hz
#sampling_rate = 1000.0  # Przykładowa częstotliwość próbkowania w Hz

# Wczytanie sygnału EKG
#file = 'nazwa_pliku'  # Zastąp nazwą pliku
#_directory = 'katalog'
#sig, _ = wfdb.rdsamp(join(_directory, file))

# Zastosowanie filtru FIR
#filtered_sig = firwin_filter(sig[:, 0], cutoff_freq, sampling_rate, filter_type='lowpass')

# Wykres przed i po filtracji
#plt.figure(figsize=(10, 6))
#plt.plot(sig[:, 0], label='Sygnał oryginalny')
#plt.plot(filtered_sig, label='Sygnał po filtracji FIR')
#plt.title('Filtracja FIR sygnału EKG')
#plt.xlabel('Czas [próbki]')
#plt.ylabel('Amplituda')
#plt.legend()
#plt.show()


"""
Hanning window
"""
def apply_hanning_window(signal):
    """
    Apply Hanning window to the input signal.

    Parameters:
    - signal: Input signal (1D numpy array).

    Returns:
    - windowed_signal: Signal after applying Hanning window with the same shape as the input signal.
    """
    window = hann(len(signal))
    windowed_signal = signal * window
    return windowed_signal

# Przykładowe wartości
#file = 'nazwa_pliku'  # Zastąp nazwą pliku
#_directory = 'katalog'
#sig, _ = wfdb.rdsamp(join(_directory, file))

# Zastosowanie okna Hanninga
#windowed_sig = apply_hanning_window(sig[:, 0])

# Wykres przed i po zastosowaniu okna Hanninga
#plt.figure(figsize=(10, 6))
#plt.plot(sig[:, 0], label='Sygnał oryginalny')
#plt.plot(windowed_sig, label='Sygnał po zastosowaniu okna Hanninga')
#plt.title('Zastosowanie okna Hanninga do sygnału EKG')
#plt.xlabel('Czas [próbki]')
#plt.ylabel('Amplituda')
#plt.legend()
#plt.show()