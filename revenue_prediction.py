"""Part C spend-model and revenue-at-risk stage interface."""
from .segmentation import run as run_revenue_pipeline

def run():
    """Run the integrated Part C pipeline that clusters and ranks revenue risk."""
    return run_revenue_pipeline()

if __name__=='__main__':
    run()
