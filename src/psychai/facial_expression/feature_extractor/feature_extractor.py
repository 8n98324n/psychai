# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Facial-expression feature extractor implementing the IFeatureExtractor interface."""

import os
import re

import numpy as np
import pandas as pd
from feat.detector import Detector

from psychai.feature.feature_extractor.feature_extractor import IFeatureExtractor


class FacialExpressionFeatureExtractor(IFeatureExtractor):
    """
    Main class for facial expression feature extraction:
    - Supports extracting all py-feat features frame-by-frame from images and videos
    - Automatically integrates features such as landmarks / AU / emotion / identity
    - Optionally adds Euclidean distances between landmarks (as geometric features)
    - Supports fast video processing based on "frame skipping sampling"
    """

    def __init__(self):
        self.fex_detector = None

    def set_configs(self, settings: dict):
        """
        Update configuration parameters according to the settings dictionary.
        If a corresponding key exists in settings, override the default value;
        if no corresponding key exists, keep the original default setting.
        """

        # 1. Default configuration
        self.default_config = {
            "landmark_model": "mobilefacenet",
            "au_model": "xgb",
            "emotion_model": "resmasknet",
            "identity_model": "facenet",
            "device": "cpu",
            "data_type": "image",
            "show_frame_images": False,
            "add_distance": False,
            "sampling_time": None,
            "sampling_frames": 30,
            "working_folder": "./",
        }

        # 2. Apply default configuration + override settings
        #   Default values written to self.xxx first; if settings has values then overwrite
        for key, default_value in self.default_config.items():
            setattr(self, key, settings.get(key, default_value))

    def get_features(self, file_path, info_type_return="aus"):
        """Set the file path and information type to return, initialize the detector if needed, and process the file to extract facial features based on the specified data type and return type."""
        self.file_path = file_path
        self.info_type_return = info_type_return

        # Initialize Detector
        if self.fex_detector is None:
            self.fex_detector = Detector(
                landmark_model=self.landmark_model,
                au_model=self.au_model,
                emotion_model=self.emotion_model,
                identity_model=self.identity_model,
                device=self.device,
            )

        if self.file_path != "":
            if self.data_type == "image":
                if self.info_type_return == "aus" or self.info_type_return == "landmarks":
                    return self._process_image(
                        self.file_path,
                        show_frame_images=self.show_frame_images,
                        face_detection_threshold=0.95,
                        add_distance=self.show_frame_images,
                        info_type_return=info_type_return,
                        muscles=False,
                    )
                elif self.info_type_return == "muscles":
                    return self._process_image(
                        self.file_path,
                        show_frame_images=self.show_frame_images,
                        face_detection_threshold=0.95,
                        add_distance=self.show_frame_images,
                        info_type_return="landmarks",
                        muscles=True,
                    )
            elif self.data_type == "video":
                return self.__process_video(
                    self.file_path,
                    sampling_frames=self.sampling_frames,
                    sampling_time=self.sampling_time,
                    show_frame_images=self.show_frame_images,
                )
            elif self.data_type == "video_folder":
                return self._process_video_folder(
                    self.file_path,
                    sampling_frames=self.sampling_frames,
                    sampling_time=self.sampling_time,
                    show_frame_images=self.show_frame_images,
                )

    def check_path_or_create(self, path):
        """
        Check if the path exists, and create it automatically if it does not.
        Commonly used for automatic path management of output file storage.
        """
        if not os.path.exists(path):
            os.makedirs(path)
        return path

    def _process_video_folder(self, file_path, sampling_frames=None, sampling_time=30, show_frame_images=False):
        """
        Batch process all videos in a folder and stack the processing results from each video into a single DataFrame.
        sampling_time is from default_config.
        """

        # Get all files in folder (excluding subfolders)
        files = [f for f in os.listdir(file_path) if os.path.isfile(os.path.join(file_path, f))]

        all_results = []  # DataFrame for stacking all videos

        index = 1
        total = len(files)

        for file in files:
            print(f"[INFO] Processing video {index}/{total}: {file}")

            # Call the original function — assume it returns a DataFrame
            if sampling_time is not None:
                df = self.__process_video(file, sampling_time=sampling_time, show_frame_images=show_frame_images)
            elif sampling_frames is not None:
                df = self.__process_video(file, sampling_frames=sampling_frames, show_frame_images=show_frame_images)

            # Make sure not to accumulate None
            if df is not None:
                all_results.append(df)

            index += 1

        print("[INFO] Finished all videos.")

        # If there are no valid results
        if len(all_results) == 0:
            print("[WARNING] No valid video results found.")
            return None

        # Stack into a summary table
        final_df = pd.concat(all_results, ignore_index=True)

        return final_df

    def _process_image(
        self,
        file_path,
        show_frame_images=False,
        face_detection_threshold=0.95,
        add_distance=False,
        info_type_return="aus",
        muscles=False,
    ):
        """
        Perform feature extraction on a single image:
        - Call py-feat's detect
        - Generate AU, emotion, landmarks, etc.
        - Optionally display visualization frame
        - Optionally add Euclidean distance between landmarks
        info_type_return: 'aus':
            'landmarks': Display facial landmarks
        """

        # Call py-feat to execute recognition (returns an object containing a DataFrame)
        result = self.fex_detector.detect(file_path, face_detection_threshold=face_detection_threshold)

        # result itself is a custom object, convert it to a DataFrame
        df = pd.DataFrame(result)

        # Remove input column (this column is only a file path, not a feature)
        df = df.drop(columns=["input"])

        # If visualization of detection boxes is needed, call the built-in visualization
        if show_frame_images:
            _ = result.plot_detections(poses=True, faces=info_type_return, muscles=muscles)

        # Whether to add landmarks geometric distance features
        if add_distance:
            df = self.__add_distance_measures(df)

        # Delete Identity-related columns (if not needed)
        df = df.loc[:, ~df.columns.str.contains("Identity")]

        return df

    def __add_distance_measures(self, df_facial_features):
        """
        Add Euclidean distances for all landmark point pairs to py-feat landmark features.
        Euclidean distances can serve as independent geometric features for modeling AU estimation or micro-expressions.

        Note:
        - Coordinates are named x_0, y_0, x_1, y_1, ...
        - Calculate distance for each point pair (i, j) and add column distance_i_j
        """

        def euclidean_distance(x1, y1, x2, y2):
            """Calculate Euclidean distance √((x2 - x1)^2 + (y2 - y1)^2)"""
            return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

        # Filter out all columns of x_i and y_i
        x_cols = [col for col in df_facial_features.columns if re.match(r"x_\d+", col)]
        y_cols = [col for col in df_facial_features.columns if re.match(r"y_\d+", col)]

        # Sort column names to ensure x_0 corresponds to y_0, order is consistent
        x_cols.sort()
        y_cols.sort()

        num_points = len(x_cols)

        # Traverse all point pairs i < j, compute Euclidean distance pairwise

        #         df_facial_features[f'distance_{i}_{j}'] = distance

        # Extract all point coordinates into NumPy
        X = df_facial_features[x_cols].to_numpy()
        Y = df_facial_features[y_cols].to_numpy()

        distance_features = {}
        k = 0

        for i in range(num_points):
            xi = X[:, i]
            yi = Y[:, i]

            for j in range(i + 1, num_points):
                dx = xi - X[:, j]
                dy = yi - Y[:, j]
                distance_features[f"distance_{i}_{j}"] = np.sqrt(dx * dx + dy * dy)
                k += 1

        df_distances = pd.DataFrame(distance_features)
        df_facial_features = pd.concat([df_facial_features, df_distances], axis=1)

        return df_facial_features

    def __get_frame_rate(self, file_path):
        """
        Get the FPS (frames per second) of the video
        """
        import cv2

        video = cv2.VideoCapture(file_path)
        frame_rate = video.get(cv2.CAP_PROP_FPS)
        video.release()
        return frame_rate

    def __get_total_frames(self, video_path):
        """
        Get the total number of frames in a video.
        Uses the OpenCV CAP_PROP_FRAME_COUNT property.
        """
        import cv2

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return total_frames

    def __process_video(self, file_path, sampling_frames=30, sampling_time=None, show_frame_images=False):
        """
        Video frame-by-frame feature extraction process (new version):
        _process_image() now returns a single-row DataFrame directly, so this function is modified to stack DataFrames directly.

        Supports two sampling methods:
        1. sampling_frames: Sample one frame every N frames
        2. sampling_time: Calculate sampling interval in seconds (automatically converted to frame count)

        Returns:
            DataFrame, each row corresponds to a sampled frame.
        """
        import cv2

        # If using second-based sampling, then convert to frame count
        if sampling_time is not None:
            frame_rate = self.__get_frame_rate(file_path)
            sampling_frames = int(sampling_time * frame_rate)

        total_frames = self.__get_total_frames(file_path)
        print(f"skip frames {sampling_frames}/{total_frames}")

        cap = cv2.VideoCapture(file_path)

        if not cap.isOpened():
            print(f"Error: Unable to open video file {file_path}")
            return None

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_rate = int(cap.get(cv2.CAP_PROP_FPS))

        print(
            f"Processing video with {frame_count} frames at {frame_rate} FPS. "
            f"Skip {sampling_frames} frames for sampling."
        )

        df_list = []

        # Traverse every frame
        for frame_idx in range(frame_count):
            ret, frame = cap.read()

            if not ret:
                print(f"Error: Failed to read frame {frame_idx}")
                break

            # Skip if sampling interval not met
            if frame_idx % sampling_frames != 0:
                continue

            # Generate temporary image filename
            file_name_without_extension = os.path.splitext(os.path.basename(file_path))[0]
            temp_filename = os.path.join(
                self.working_folder, f"temp_{file_name_without_extension}_frame_{frame_idx}.jpg"
            )

            # Save current sampling frame
            cv2.imwrite(temp_filename, frame)

            # New version _process_image() → directly returns one row DataFrame
            df_row = self._process_image(temp_filename, show_frame_images=show_frame_images, add_distance=True)

            # Delete temporary files
            os.remove(temp_filename)

            if df_row is None or df_row.empty:
                print(f"Warning: No features detected in frame {frame_idx}")
                continue

            # Add frame index column (if your df does not have frame)
            df_row = df_row.copy()
            df_row["frame"] = frame_idx

            df_list.append(df_row)

        cap.release()

        # Merge all DataFrames finally
        if len(df_list) > 0:
            df_features = pd.concat(df_list, ignore_index=True)
            print(f"Extracted features for {len(df_list)} sampled frames.")
            return df_features

        print("No features extracted.")
        return None

    #     Two sampling methods:
    #     1. sampling_frames: sample once every N frames (default 1800 frames)
    #     2. sampling_time: Calculate sampling interval in time (seconds)


# Backward-compatible alias for legacy notebooks/scripts with typo in class name
FacialExpresionFeatureExtractor = FacialExpressionFeatureExtractor
