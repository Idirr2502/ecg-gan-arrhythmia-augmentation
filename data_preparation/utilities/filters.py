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
    # Initialize the adaptive filter weights
    weights = np.zeros(order)

    # Initialize the input signal buffer
    buffer_signal = np.zeros(order)

    # Initialize the output signal buffer
    filtered_signal = np.zeros_like(signal)

    # Apply the adaptive filter (LMS)
    for i in range(len(signal)):
        # Update the signal buffer
        buffer_signal[1:] = buffer_signal[:-1]
        buffer_signal[0] = signal[i]

        # Adaptive filter output
        output = np.dot(weights, buffer_signal)

        # Compute the error
        error = signal[i] - output

        # Update the adaptive filter weights
        weights = weights + mu * error * buffer_signal

        # Store the filtered sample
        filtered_signal[i] = output

    return filtered_signal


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

    # Design the FIR filter
    taps = firwin(filter_order, normalized_cutoff_freq, pass_zero=(filter_type == 'lowpass' or filter_type == 'bandpass'))

    # Apply the FIR filter to the signal
    filtered_signal = filtfilt(taps, 1.0, signal)

    return filtered_signal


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
