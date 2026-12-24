# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Text feature extraction: tokenization (incl. Chinese), sentiment features, TF-IDF features,
and cleanup of model-returned text.
"""
from psychai.feature.feature_extractor.feature_extractor import IFeatureExtractor
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import jieba
import string
import pandas as pd


class NLPFeatureExtractor(IFeatureExtractor):
    """Extract NLP features from text data including cleaning, tokenization, and sentiment analysis using multilingual models."""

    def __init__(self):
        pass

    def clean_and_tokenize(
        self, df: pd.DataFrame, column_name: str = "transcription", substrings_to_remove=None
    ) -> str:
        """Clean, normalize, and tokenize text in a DataFrame column by removing LLM artifacts, non-Chinese characters, specified substrings, and splitting Chinese text into tokens. Return the processed DataFrame."""
        if substrings_to_remove is None:
            substrings_to_remove = []
        df_copy = df.copy()
        df_copy[column_name] = df_copy[column_name].apply(self.clean_llm_returned_text)
        df_copy[column_name] = df_copy[column_name].apply(self.remove_non_chinese)
        df_copy[column_name] = df_copy[column_name].apply(self.remove_substrings, args=(substrings_to_remove,))
        df_copy = df_copy.reset_index(drop=True)
        df_copy[column_name] = df_copy[column_name].apply(self.chinese_tokenize)
        return df_copy

    def add_sentiment_features(
        self,
        df: pd.DataFrame,
        column_name: str,
        model_name: str = "SchuylerH/bert-multilingual-go-emtions",
        score_threshold: float = 0.6,
        min_word_count: int = 10,
        path_huggingface_cache="",
    ):
        """
        Add emotion features to the text using the multilingual GoEmotions model,
        and append the resulting columns directly back to the original DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            The original data
        column_name : str
            The text column name (e.g. \'transcription\')
        model_name : str
            The HuggingFace model name
        score_threshold : float
            The emotion confidence threshold
        min_word_count : int
            The minimum word-count threshold

        Returns
        -------
        pd.DataFrame
            The DataFrame with emotion features added
        """

        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

        df_out = df.copy()

        # 1. Load the model
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=path_huggingface_cache)

        model = AutoModelForSequenceClassification.from_pretrained(model_name, cache_dir=path_huggingface_cache)

        device_id = 0 if torch.cuda.is_available() else -1

        classifier = pipeline(
            task="sentiment-analysis", model=model, tokenizer=tokenizer, device=device_id, return_all_scores=True
        )

        # 2. Batch emotion prediction (whole column)
        texts = df_out[column_name].fillna("").tolist()

        results = classifier(texts)

        # Emotion labels (assumed consistent across all rows)
        emotion_labels = [e["label"] for e in results[0]]

        # 3. Initialize emotion columns
        for label in emotion_labels:
            df_out[f"emotion_{label}"] = 0.0

        # 4. Fill in emotion scores
        for i, row_result in enumerate(results):
            for emotion in row_result:
                df_out.at[i, f"emotion_{emotion['label']}"] = emotion["score"]

        # 5. Generate the dominant emotion label
        emotion_cols = [f"emotion_{lbl}" for lbl in emotion_labels]

        def relabel_emotion(row):
            word_count = len(str(row[column_name]).split())
            max_col = row[emotion_cols].idxmax()
            max_score = row[max_col]

            if max_score < score_threshold or word_count < min_word_count:
                return "na"

            return max_col.replace("emotion_", "")

        df_out["emotion_relabeled"] = df_out.apply(relabel_emotion, axis=1)

        return df_out

    #             df_read_sentiment.at[i, emotion['label']] = emotion['score']

    def add_tfidf_features(self, df, column_name):

        # Initialize TF-IDF Vectorizer
        """Compute TF-IDF features from text in the specified column and concatenate them as new columns to the original dataframe, preserving row alignment."""
        tfidf = TfidfVectorizer()

        # Convert the processed text data to TF-IDF features
        fitted_tfidf = tfidf.fit_transform(df[column_name])

        df_tfidf = pd.DataFrame(
            fitted_tfidf.toarray(),
            columns=tfidf.get_feature_names_out(),
            index=df.index,  # Very important: ensure row alignment
        )

        df_read_extended = pd.concat([df, df_tfidf], axis=1)
        return df_read_extended

    # Function to remove specified substrings from a text
    def remove_substrings(self, text, substrings):
        """Remove all occurrences of each substring from text and return the result with leading and trailing whitespace stripped."""
        for substring in substrings:
            text = text.replace(substring, "")  # Replace each substring with an empty string
        return text.strip()  # Strip any leading/trailing whitespace

    def chinese_tokenize(self, text):
        # Tokenize the Chinese text using jieba
        """Tokenize Chinese text using jieba, remove punctuation, and return the tokens joined by spaces."""
        tokens = jieba.lcut(text)

        # Remove punctuation
        tokens = [word for word in tokens if word not in string.punctuation]

        return " ".join(tokens)

    # Function to remove all non-Chinese characters
    def remove_non_chinese(self, text):
        """Remove all non-Chinese characters from text, keeping only CJK unified ideographs."""
        return re.sub(r"[^\u4e00-\u9fff]", "", text)

    def clean_llm_returned_text(self, text):
        """
        Clean the text returned by the LLM by extracting the content between specific markers.
        Purpose:
        - The text returned by your LLM may contain formatting markers, such as <|notimestamps|> ... <|endoftext|>
        - This function extracts the truly valid content between the two

        Parameters:
            text: The entire string returned by the LLM

        Returns:
            The cleaned text (if the format does not match, it is returned unchanged)
        """

        # Start marker (used by the LLM to mark the true start of the content)
        start_marker = "<|notimestamps|>"
        # End marker
        end_marker = "<|endoftext|>"

        # If the text contains both markers, perform extraction
        if start_marker in text and end_marker in text:
            # Find the character positions of the start and end
            start_idx = text.find(start_marker) + len(start_marker)
            end_idx = text.find(end_marker)

            # Extract the content between the markers and strip leading/trailing whitespace
            return text[start_idx:end_idx].strip()
        else:
            # If the markers are not found, return the original text
            return text
