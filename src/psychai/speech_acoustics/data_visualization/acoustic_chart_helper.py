# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Acoustic visualisation helpers: waveform, spectrogram, MFCC, and chroma plots."""

import librosa
import matplotlib.pyplot as plt
import numpy as np

from psychai.visualization.chart_helper import ChartHelper


class AcousticChartHelper(ChartHelper):
    """Provide helper methods to visualize acoustic features of audio files, including waveforms, spectrograms, and mel-frequency cepstral coefficients. Load audio from file paths or accept pre-loaded audio arrays and sampling rates, then display the corresponding visualization using matplotlib and librosa."""

    def __init__(self):
        pass

    def ShowWaveformWithPath(self, file_path):
        """Load an audio file from the given path and display its waveform, returning the audio time series and sample rate."""
        y, sr = librosa.load(file_path, sr=None)
        self.ShowWaveform(y, sr)
        return y, sr

    def ShowWaveform(self, y, sr):
        """Display an audio waveform using matplotlib and librosa, with time on the x-axis and amplitude on the y-axis."""
        plt.figure(figsize=(14, 5))
        librosa.display.waveshow(y, sr=sr)
        plt.title("Waveform")
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.show()

    def ShowSpectrogramWithPath(self, file_path):
        """Load audio from file path and display its spectrogram, returning the audio time series and sample rate."""
        y, sr = librosa.load(file_path, sr=None)
        self.ShowSpectrogram(y, sr)
        return y, sr

    def ShowSpectrogram(self, y, sr):
        """Compute and display the log-frequency power spectrogram of an audio signal, showing amplitude in decibels with time and frequency axes."""
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        plt.figure(figsize=(14, 5))
        librosa.display.specshow(D, sr=sr, x_axis="time", y_axis="log", cmap="coolwarm")
        plt.colorbar(format="%+2.0f dB")
        plt.title("Log-frequency Power Spectrogram")
        plt.xlabel("Time (s)")
        plt.ylabel("Frequency (Hz)")
        plt.show()

    def ShowMFCCWithPath(self, file_path):
        """Load audio from file_path using librosa, compute and display its MFCC representation, and return the audio time series and sample rate."""
        y, sr = librosa.load(file_path, sr=None)
        self.ShowMFCC(y, sr)
        return y, sr

    def ShowMFCC(self, y, sr):
        """Extract 13 Mel-frequency cepstral coefficients from audio and display them as a color-mapped spectrogram with time and coefficient axes."""
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        plt.figure(figsize=(14, 5))
        librosa.display.specshow(mfccs, x_axis="time", sr=sr, cmap="viridis")
        plt.colorbar()
        plt.title("MFCC")
        plt.xlabel("Time (s)")
        plt.ylabel("MFCC Coefficients")
        plt.show()

    def ShowChromaWithPath(self, file_path):
        """Load an audio file from the given path and display its chromagram, then return the audio time series and sample rate."""
        y, sr = librosa.load(file_path, sr=None)
        self.ShowChroma(y, sr)
        return y, sr

    def ShowChroma(self, y, sr):
        """Extract and display chroma features from audio as a time-chroma heatmap with labeled axes and color scale."""
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        plt.figure(figsize=(14, 5))
        librosa.display.specshow(chroma, x_axis="time", y_axis="chroma", sr=sr, cmap="coolwarm")
        plt.colorbar()
        plt.title("Chroma Features")
        plt.xlabel("Time (s)")
        plt.ylabel("Chroma")
        plt.show()

    def ShowZeroCrossingRateWithPath(self, file_path):
        """Load an audio file from the given path and display its zero crossing rate, returning the audio time series and sample rate."""
        y, sr = librosa.load(file_path, sr=None)
        self.ShowZeroCrossingRate(y, sr)
        return y, sr

    def ShowZeroCrossingRate(self, y, sr):
        """Compute and display the zero crossing rate of an audio signal as a line plot with frame index on the x-axis and rate on the y-axis."""
        zcr = librosa.feature.zero_crossing_rate(y)
        plt.figure(figsize=(14, 5))
        plt.plot(zcr[0])
        plt.title("Zero Crossing Rate")
        plt.xlabel("Frame")
        plt.ylabel("Rate")
        plt.show()

    def ShowSpectralCentroidWithPath(self, file_path):
        """Load an audio file from the given file path and display its spectral centroid, returning the audio time series and sample rate."""
        y, sr = librosa.load(file_path, sr=None)
        self.ShowSpectralCentroid(y, sr)
        return y, sr

    def ShowSpectralCentroid(self, y, sr):
        """Compute and display the spectral centroid of an audio signal as a log-scale plot over time."""
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        frames = range(len(spectral_centroid))
        times = librosa.frames_to_time(frames, sr=sr)
        plt.figure(figsize=(14, 5))
        plt.semilogy(times, spectral_centroid, label="Spectral Centroid")
        plt.xlabel("Time (s)")
        plt.ylabel("Frequency (Hz)")
        plt.title("Spectral Centroid")
        plt.legend()
        plt.show()

    def ShowSpectralBandwidthWithPath(self, file_path):
        """Load an audio file and display its spectral bandwidth, returning the audio time series and sample rate."""
        y, sr = librosa.load(file_path, sr=None)
        self.ShowSpectralBandwidth(y, sr)
        return y, sr

    def ShowSpectralBandwidth(self, y, sr):
        """Compute and display the spectral bandwidth of an audio signal as a function of time on a semi-logarithmic plot."""
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        frames = range(len(spectral_bandwidth))
        times = librosa.frames_to_time(frames, sr=sr)
        plt.figure(figsize=(14, 5))
        plt.semilogy(times, spectral_bandwidth, label="Spectral Bandwidth")
        plt.xlabel("Time (s)")
        plt.ylabel("Bandwidth (Hz)")
        plt.title("Spectral Bandwidth")
        plt.legend()
        plt.show()


# Backward-compatible alias for legacy scripts with typo in class name
AccousticChartHelper = AcousticChartHelper
