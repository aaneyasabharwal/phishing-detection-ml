"""Train, evaluate and register a phishing-detection model.

    python main.py                  # full hyperparameter grids (a few minutes)
    python main.py --profile quick  # tiny grids, for a fast smoke run
    python main.py --no-promote     # assess the new model but keep the current champion
"""
from networksecurity.pipeline.training_pipeline import main

if __name__ == "__main__":
    main()
