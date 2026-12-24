# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""ROUGE-based evaluation of generated text against references."""
from rouge_score import rouge_scorer
import pandas as pd


class PsychAIRougeEvaluator:
    """Evaluate text predictions against ground truth using ROUGE metrics, computing precision, recall, and F-measure scores across rouge1, rouge2, and rougeL variants."""

    def __init__(self, tasks=["rouge1", "rouge2", "rougeL"]):
        self.rouge_scorer = rouge_scorer.RougeScorer(tasks, use_stemmer=True)

    def rouge_evaluation(self, df):
        # print results
        """Compute ROUGE metrics on predictions in a dataframe, print sample scores and aggregated statistics, and return the full metrics dataframe."""
        self.get_rouge_score(df.loc[0, "ground_truth"], df.loc[0, "Predictions"])

        evaluation_df_stats = self.calculate_metrics(df, prediction_col="Predictions")
        print(evaluation_df_stats)
        print("Mean rougeL_precision is", evaluation_df_stats.rougeL_precision.mean())
        print("Mean rougeL_recall is", evaluation_df_stats.rougeL_recall.mean())
        print("Mean rougeL_fmeasure is", evaluation_df_stats.rougeL_fmeasure.mean())

        return evaluation_df_stats

    def get_rouge_score(self, groundTruth, prediction):
        """Function to compute rouge score.

        Args:
          groundTruth: The ground truth text.
          prediction: The predicted text.
        Returns:
          The rouge score.
        """
        scores = self.rouge_scorer.score(target=groundTruth, prediction=prediction)
        return scores

    def calculate_metrics(self, val_df, prediction_col="Predictions"):
        """Calculate ROUGE scores for each row in the validation dataframe, comparing ground truth against predictions, and return results as a dataframe with precision, recall, and F-measure for ROUGE-1, ROUGE-2, and ROUGE-L."""
        records = []

        for _, instance in val_df.iterrows():
            gt = instance["ground_truth"]
            pred = instance[prediction_col]

            if pd.isna(gt) or pd.isna(pred):
                continue

            scores = self.get_rouge_score(gt, pred)

            records.append(
                {
                    "rouge1_precision": scores["rouge1"].precision,
                    "rouge1_recall": scores["rouge1"].recall,
                    "rouge1_fmeasure": scores["rouge1"].fmeasure,
                    "rouge2_precision": scores["rouge2"].precision,
                    "rouge2_recall": scores["rouge2"].recall,
                    "rouge2_fmeasure": scores["rouge2"].fmeasure,
                    "rougeL_precision": scores["rougeL"].precision,
                    "rougeL_recall": scores["rougeL"].recall,
                    "rougeL_fmeasure": scores["rougeL"].fmeasure,
                }
            )

        return pd.DataFrame(records)
