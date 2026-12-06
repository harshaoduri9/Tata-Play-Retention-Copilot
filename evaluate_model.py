"""Validate and summarize the saved held-out churn score file."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent

def evaluate_saved_scores():
    """Check the required saved test score schema and row count and return the frame."""
    scores=pd.read_csv(ROOT/'outputs/test_scores.csv')
    expected=['subscriber_id','churn_probability','churned']
    if list(scores.columns)!=expected or len(scores)!=480:
        raise ValueError('Expected the 480-row held-out score artifact with the required columns.')
    return scores

if __name__=='__main__':
    frame=evaluate_saved_scores()
    print(f'Validated held-out scores: {len(frame)} rows; mean predicted churn probability {frame.churn_probability.mean():.4f}')
