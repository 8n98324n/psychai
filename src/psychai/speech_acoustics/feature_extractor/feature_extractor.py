# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Speech processing: transcription (SpeechToTextExtractor) and acoustic feature extraction
with silence trimming, segmentation, caching, and summarisation (SpeechFeatureExtractor).
"""


#             features[f'mfcc_{i+1}_mu'] = np.mean(mfcc)
#             features[f'mfcc_{i+1}_std'] = np.std(mfcc)

#             features[f'chroma_{i+1}_mu'] = np.mean(chroma_value)
#             features[f'chroma_{i+1}_std'] = np.std(chroma_value)

#             features[f'spectral_contrast_{i+1}_mu'] = np.mean(contrast)
#             features[f'spectral_contrast_{i+1}_std'] = np.std(contrast)

#             features[f'tonnetz_{i+1}_mu'] = np.mean(tonnetz_value)
#             features[f'tonnetz_{i+1}_std'] = np.std(tonnetz_value)


#         finally:


import librosa
import opensmile
import numpy as np
import os
import pickle
import soundfile as sf
import pandas as pd
from psychai.feature.feature_extractor.feature_extractor import IFeatureExtractor


class SpeechToTextExtractor:
    """Extract speech from an audio file by loading audio, resampling to 16 kHz, processing into features, and running inference on a specified device with optional half-precision mode."""

    def __init__(self, processor, model):
        self.processor = processor
        self.model = model
        pass

    def convert_audio_to_text_with_file_path(
        self,
        file_path,
        use_gpu: bool = True,
        fp16: bool = True,
    ):
        """Convert an audio file to text using the model, loading audio from the specified file path, resampling to 16 kHz, extracting features, and running inference on the specified device with optional GPU acceleration and half-precision."""
        import torch
        import librosa
        import pandas as pd

        # 1. Select the run device
        if use_gpu and torch.cuda.is_available():
            device = torch.device("cuda")
            dtype = torch.float16 if fp16 else torch.float32
        else:
            device = torch.device("cpu")
            dtype = torch.float32

        self.model = self.model.to(device=device, dtype=dtype)
        self.model.eval()

        # 2. Load audio (explicitly mono)
        signal, sr = librosa.load(file_path, sr=None, mono=True)

        # 3. Resample
        if sr != 16000:
            signal = librosa.resample(signal, orig_sr=sr, target_sr=16000)

        # 4. Feature extraction
        inputs = self.processor(signal, sampling_rate=16000, return_tensors="pt")

        inputs["input_features"] = inputs["input_features"].to(device=device, dtype=self.model.dtype)

        # 5. Force Chinese decoding (key step)
        forced_decoder_ids = self.processor.get_decoder_prompt_ids(language="zh", task="transcribe")

        with torch.no_grad():
            predicted_ids = self.model.generate(**inputs, forced_decoder_ids=forced_decoder_ids)

        # 6. Decode
        transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)

        return pd.DataFrame(transcription, columns=["transcription"])


class SpeechFeatureExtractor(IFeatureExtractor):
    """Extract leading and trailing silence from an audio waveform by computing RMS energy and removing frames below a specified threshold, preserving only segments meeting minimum speech duration."""

    def __init__(self, path_cache=r"./"):
        self.path_cache = path_cache

    def trim_silence(
        self,
        y: np.ndarray,
        sr: int,
        frame_length: int = 2048,
        hop_length: int = 512,
        top_db: float = 25,
        min_speech_duration: float = 0.1,
    ):
        """
        Remove leading and trailing silence from a waveform.

        Parameters
        ----------
        y : np.ndarray
            Audio time series (1D).
        sr : int
            Sampling rate.
        frame_length : int
            Frame length for RMS calculation.
        hop_length : int
            Hop length for RMS calculation.
        top_db : float
            Threshold (in dB) below reference RMS to consider silence.
        min_speech_duration : float
            Minimum speech duration to keep (seconds).

        Returns
        -------
        np.ndarray
            Trimmed waveform.
        """

        if y.size == 0:
            return y

        # Compute RMS energy
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]

        # Convert RMS to dB
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)

        # Speech frames above threshold
        speech_frames = rms_db > -top_db

        if not np.any(speech_frames):
            return np.array([], dtype=y.dtype)

        # Convert frame indices to sample indices
        frames = np.where(speech_frames)[0]
        start_sample = frames[0] * hop_length
        end_sample = min(len(y), frames[-1] * hop_length + frame_length)

        # Enforce minimum speech duration
        if (end_sample - start_sample) < int(min_speech_duration * sr):
            return np.array([], dtype=y.dtype)

        return y[start_sample:end_sample]

    def extract_features_with_file_path(self, file_name, method="librosa"):
        """Load an audio file, extract features using the specified method, and return them as a single-row DataFrame with feature names as columns."""
        audio_time_series, sample_rate = librosa.load(file_name, sr=None)
        info = sf.info(file_name)
        base_name = os.path.basename(file_name)
        features, names = self.extract_features(audio_time_series, sample_rate, base_name, 0, method, info)
        features = np.asarray(features).reshape(1, -1)
        df_result = pd.DataFrame(features, columns=names)

        return df_result

    def extract_features(
        self, audio_time_series, sample_rate, base_name="", i=0, method="librosa", info=None, to_trim_silence=False
    ):
        """Extract audio features using the specified method, optionally trimming silence first. Supports librosa or opensmile extraction with various opensmile feature sets. Return a tuple of feature array and feature names."""
        if to_trim_silence:
            audio_time_series = self.trim_silence(audio_time_series, sample_rate)
        if method == "librosa":
            features, names = self._extract_librosa_features(audio_time_series, sample_rate, base_name, i)
        elif method == "opensmile":
            features, names = self._extract_opensmile_features(
                audio_time_series, sample_rate, base_name, i, feature_set=opensmile.FeatureSet.GeMAPS, info=info
            )
        elif method == "opensmile_GeMAPS":
            features, names = self._extract_opensmile_features(
                audio_time_series, sample_rate, base_name, i, feature_set=opensmile.FeatureSet.GeMAPS, info=info
            )
        elif method == "opensmile_eGeMAPS":
            features, names = self._extract_opensmile_features(
                audio_time_series, sample_rate, base_name, i, feature_set=opensmile.FeatureSet.eGeMAPS, info=info
            )
        elif method == "opensmile_ComParE_2016":
            features, names = self._extract_opensmile_features(
                audio_time_series, sample_rate, base_name, i, feature_set=opensmile.FeatureSet.ComParE_2016, info=info
            )
        elif method == "opensmile_IS09_emotion":
            features, names = self._extract_opensmile_features(
                audio_time_series, sample_rate, base_name, i, feature_set=opensmile.FeatureSet.IS09_emotion, info=info
            )
        else:
            raise ValueError("Invalid extraction method. Choose 'librosa' or 'opensmile'.")
        return features, names

    # Feature extraction function using OpenSmile
    def _extract_opensmile_features(
        self,
        audio_time_series,
        sample_rate,
        file_name,
        seq: int = 0,
        feature_set=opensmile.FeatureSet.eGeMAPS,
        remove_temporal_file=True,
        info=None,
    ):

        # Save segment to a temporary WAV file (needed for OpenSmile)
        temp_file = os.path.join(self.path_cache, file_name)
        if info is not None:
            sf.write(
                temp_file, audio_time_series, sample_rate, subtype=info.subtype
            )  # Using soundfile to write the WAV file
        else:
            sf.write(
                temp_file, audio_time_series, sample_rate, subtype="PCM_16"
            )  # Using soundfile to write the WAV file
        print(f"[File:{temp_file}. Written to temp file for opensmile processing.]")

        try:
            # Initialize OpenSmile and process the file
            smile = opensmile.Smile(
                feature_set=feature_set,
                feature_level=opensmile.FeatureLevel.Functionals,
            )
            result = smile.process_file(temp_file)
            result["seq"] = seq
            features = result.values.flatten()
            print(f"[File:{file_name}. Processed by opensmile.]")

        finally:
            # Delete the temporary file after processing
            if remove_temporal_file:
                if os.path.exists(temp_file):
                    os.remove(temp_file)

        return features, result.columns

    # Segment audio and process each segment
    def segment_and_extract_features(
        self, file, extraction_methods=["librosa"], to_trim_silence=False, segment_length=20
    ):
        """Load an audio file, optionally trim silence, divide it into fixed-length segments, extract features from each segment using specified methods, and return results as a DataFrame with one row per segment."""
        num_segments = 0
        audio_time_series, sample_rate = librosa.load(file, sr=None)
        if to_trim_silence:
            audio_time_series = self.trim_silence(audio_time_series, sample_rate)

        if segment_length == 0:  # No segment
            segment_samples = len(audio_time_series)
            num_segments = 1
        else:
            segment_samples = int(segment_length * sample_rate)  # Convert segment length to samples
            num_segments = len(audio_time_series) // segment_samples  # Calculate number of full segments
        base_name = os.path.basename(file)
        # Process each segment
        all_features = []
        feature_names = []

        for i in range(num_segments):
            segment = audio_time_series[i * segment_samples : (i + 1) * segment_samples]
            segment_features = []

            try:
                for method in extraction_methods:
                    features, names = self.extract_features(
                        segment, sample_rate, base_name, i, method, info=sf.info(file)
                    )
                    # Extend features and names
                    segment_features.extend(features)
                    if i == 0:
                        feature_names.extend(names)  # Only add names once
            except Exception as e:
                print(f"Error for {file} segment:{i}. method:{method}. Error:{e}")

            all_features.append(segment_features)

        # Convert features list to numpy array for uniform output
        if num_segments > 0:
            df_result = pd.DataFrame(np.array(all_features), columns=feature_names)
            return df_result
        else:
            return None

    def _extract_librosa_features(self, y, sr, file_name, seq: int = 0):

        # Extract features
        features = {}

        # 1. Zero-Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features["zero_crossing_rate_mu"] = np.mean(zcr)
        features["zero_crossing_rate_std"] = np.std(zcr)

        # 2. Spectral Centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features["spectral_centroid_mu"] = np.mean(spectral_centroid)
        features["spectral_centroid_std"] = np.std(spectral_centroid)

        # 3. Spectral Bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features["spectral_bandwidth_mu"] = np.mean(spectral_bandwidth)
        features["spectral_bandwidth_std"] = np.std(spectral_bandwidth)

        # 4. MFCCs (Mel-frequency cepstral coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i, mfcc in enumerate(mfccs):
            features[f"mfcc_{i+1}_mu"] = np.mean(mfcc)
            features[f"mfcc_{i+1}_std"] = np.std(mfcc)

        # 5. Chroma Features
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        for i, chroma_value in enumerate(chroma):
            features[f"chroma_{i+1}_mu"] = np.mean(chroma_value)
            features[f"chroma_{i+1}_std"] = np.std(chroma_value)

        # 6. Spectral Contrast
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        for i, contrast in enumerate(spectral_contrast):
            features[f"spectral_contrast_{i+1}_mu"] = np.mean(contrast)
            features[f"spectral_contrast_{i+1}_std"] = np.std(contrast)

        # 7. Tonnetz (Tonal Centroids)
        tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
        for i, tonnetz_value in enumerate(tonnetz):
            features[f"tonnetz_{i+1}_mu"] = np.mean(tonnetz_value)
            features[f"tonnetz_{i+1}_std"] = np.std(tonnetz_value)

        features["seq"] = seq
        # Convert features to a DataFrame for better presentation
        features_df = pd.DataFrame([features])

        print(f"[File:{file_name}. Processed by librosa.]")
        return features_df.to_numpy().flatten(), features_df.columns

    def extract_features_with_cache(self, file_path, pickle_folder=""):
        # Check if pickle_folder is specified
        """Extract audio features from a file, loading from cache if available or computing and caching them otherwise. Returns a tuple of features array and feature names list."""
        if pickle_folder:
            # Ensure the pickle folder exists
            os.makedirs(pickle_folder, exist_ok=True)

            # Generate the pickle file path based on the input file name
            base_name = os.path.basename(file_path)
            pickle_file_path = os.path.join(pickle_folder, f"{base_name}.pkl")

            # Check if the pickle file already exists
            if os.path.exists(pickle_file_path):
                # Load features from the pickle file
                try:
                    with open(pickle_file_path, "rb") as f:
                        features, feature_names = pickle.load(f)
                    print(f"Loaded features from {pickle_file_path}")
                    return features, feature_names
                except Exception as e:
                    print(f"Error loading pickle file: {e}")

        # If pickle_folder is empty or pickle file does not exist, run the feature extraction
        try:
            features, feature_names = self.segment_and_extract_features(
                file_path, extraction_methods=["librosa", "opensmile"]
            )

            # Save the result to a pickle file if pickle_folder is specified
            if pickle_folder:
                with open(pickle_file_path, "wb") as f:
                    pickle.dump((features, feature_names), f)
                print(f"Features saved to {pickle_file_path}")

            return features, feature_names
        except Exception as e:
            print(f"Error: {e}")
            return None, None

    def summarized_data(self, df):

        # Extract features using multiple strategies and plot them
        """Summarize DataFrame features using mean, variance, max, and end-to-begin strategies, grouped by file column. Return the processed results."""
        strategies = ["mean", "variance", "max", "end_to_begin"]

        # Summarize features using the specified strategies
        import psychai

        processor = psychai.feature.feature_extraction.feature_processor.FeatureProcessor()
        df_results = processor.summarize_features_by_column(df, strategies, group_by_column="files")

        return df_results
