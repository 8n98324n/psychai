# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Google Cloud Storage helpers: upload videos and JSONL files, read video/image bytes from GCS."""


import os
import pandas as pd
from google.cloud import storage
import google.cloud.aiplatform as aiplatform
from rouge_score import rouge_scorer
import json
from google.oauth2 import service_account


class StorageHelper:
    """Manage Google Cloud Storage interactions for video file uploads, with configurable project, region, bucket, target prefix, and supported video file extensions."""

    def __init__(
        self,
        project_id="llm-1-439114",
        region="us-west1",
        bucket_name="llm_moral_emotion",
        target_prefix="videos/",  # Target subdirectory (files will be uploaded to gs://TARGET_BUCKET_NAME/TARGET_PREFIX/...)
        video_extensions=(".mp4", ".avi", ".mov", ".mkv", ".wmv"),  # Supported video file extensions (lowercase)
        #  Replace this with the actual path to your local service account JSON key file
        path_to_sa_key="",
    ):

        self.project_id = project_id
        self.region = region
        self.bucket_name = bucket_name
        self.target_prefix = (
            target_prefix  # Target subdirectory (files will be uploaded to gs://TARGET_BUCKET_NAME/TARGET_PREFIX/...)
        )
        self.video_extensions = video_extensions  # Supported video file extensions (lowercase)

        #  Replace this with the actual path to your local service account JSON key file
        self.path_to_sa_key = path_to_sa_key

        # Explicitly specify the required SCOPES

        self.bucket_uri = f"gs://{self.bucket_name}"

        _ = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

        # Load service account information from local file (JSON content)
        with open(self.path_to_sa_key, "r", encoding="utf-8") as f:
            credentials_info = json.load(f)

        # Create Credentials object
        # Create an authentication object from the loaded JSON information via the service_account module
        credentials = service_account.Credentials.from_service_account_info(credentials_info)
        print("Credential object created successfully.")

        # Initialize Storage Client and pass in credentials object directly
        # This way bypasses the GOOGLE_APPLICATION_CREDENTIALS environment variable
        self.storage_client = storage.Client(credentials=credentials)
        print("Google Cloud Storage client initialized successfully.")

        aiplatform.init(project=self.project_id, location=self.region, credentials=credentials)

    def upload_videos_from_df(
        self,
        df: pd.DataFrame,
        column_name: str,
    ):
        """
        Upload files to GCS based on the file_location column of df, and add a url_bucket_file column.

        Args:
            df (pd.DataFrame):
                Must contain the file_location column (local file path).
            column_name: str: The name of the column specifying the local file path.
            bucket_name (str): GCS bucket name.
            target_prefix (str): The sub-path under the bucket to upload to, e.g. "videos/".
            video_extensions (tuple): Supported video file extensions, e.g. (".mp4", ".mov").
            storage_client (storage.Client): An initialized GCS client.

        Returns:
            pd.DataFrame: A url_bucket_file column will be added.
        """

        # Check field
        if column_name not in df.columns:
            raise ValueError(f"DataFrame must contain '{column_name}' column.")

        # Bucket object
        try:
            bucket = self.storage_client.bucket(self.bucket_name)
        except Exception as e:
            raise RuntimeError(f"Unable to access bucket '{self.bucket_name}', error: {e}")

        df = df.copy()  # Avoid modifying the original df
        df["url_bucket_file"] = None

        upload_count = 0
        skip_count = 0

        for idx, row in df.iterrows():

            local_path = str(row[column_name])

            # Check if file exists
            if not isinstance(local_path, str) or not os.path.isfile(local_path):
                print(f"[SKIP] Index {idx}: File does not exist -> {local_path}")
                continue

            filename = os.path.basename(local_path)

            # Check file extension
            if not filename.lower().endswith(self.video_extensions):
                print(f"[Skip non-video] {filename}")
                continue

            # Establish blob name
            blob_name = f"{self.target_prefix}{filename}"
            blob = bucket.blob(blob_name)

            # If GCS already exists → skip
            if blob.exists():
                print(f"[Skip] GCS already exists: {blob_name}")
                skip_count += 1
                df.at[idx, "url_bucket_file"] = f"gs://{self.bucket_name}/{blob_name}"
                continue

            # Upload
            try:
                blob.upload_from_filename(local_path)
                upload_count += 1
                print(f"[Upload successful] {filename} → {blob_name}")
                df.at[idx, "url_bucket_file"] = f"gs://{self.bucket_name}/{blob_name}"

            except Exception as e:
                print(f"[Error] Index {idx} upload failed: {filename}, error: {e}")

        print("\n--- df batch upload complete ---")
        print(f"Upload successful: {upload_count}")
        print(f"Skip (Already exists): {skip_count}")
        print(f"Total processed: {upload_count + skip_count}")

        return df

    # read a image bytes file present in GCS bucket

    # Read video file bytes from GCS bucket

    def read_video_bytes_from_gcs(self, bucket_name, blob_name, storage_client):
        """
        Read the byte content of a video file from a GCS bucket.

        Args:
        bucket_name: The name of the GCS bucket.
        blob_name: The name of the file (blob) inside the bucket (e.g.: 'videos/clip.mp4').
        storage_client: An initialized google.cloud.storage.Client instance.

        Returns:
        The content of the video file, as a bytes object.
        """

        # Get the specified bucket
        bucket = storage_client.bucket(bucket_name)
        # Get the specified blob (file)
        blob = bucket.blob(blob_name)

        # Download the entire file content as a bytes object
        video_bytes = blob.download_as_bytes()

        return video_bytes

    def read_image_bytes_from_gcs(self, bucket_name, blob_name, storage_client):
        """Reads image bytes from a GCS bucket.

        Args:
        bucket_name: The name of the GCS bucket.
        blob_name: The name of the blob (file) within the bucket.

        Returns:
        The image bytes as a bytes object.
        """

        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_name)

        image_bytes = blob.download_as_bytes()

        return image_bytes

    def upload_jsonl(self, prefix, path_local_file):

        # 3. Define GCS target file path (equivalent to {BUCKET_URI}/train/train.jsonl)
        # Files will be saved to the train/ directory of the target bucket, with filenames unchanged
        """Upload a local JSONL file to a GCS bucket under the specified prefix directory, returning the GCS URI on success or printing an error if the local file does not exist."""
        TARGET_BLOB_NAME = f"{prefix}/{os.path.basename(path_local_file)}"
        # --- Authentication and execute upload (Equivalent to !gsutil cp train.jsonl {BUCKET_URI}/train/) ---

        # Get target bucket object
        bucket = self.storage_client.bucket(self.bucket_name)

        # Create target Blob (file) object
        blob = bucket.blob(TARGET_BLOB_NAME)

        # Check if local file exists
        if not os.path.exists(path_local_file):
            print(f"Error: Local file not found: {path_local_file}")
        else:
            # Execute file upload operation
            blob.upload_from_filename(path_local_file)

            # Print upload success message
            print(
                f"Successfully uploaded local file '{path_local_file}' to GCS: gs://{self.bucket_name}/{TARGET_BLOB_NAME}"
            )

            return f"gs://{self.bucket_name}/{TARGET_BLOB_NAME}"
