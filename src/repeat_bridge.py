"""Run four additional matched training seeds without changing seed 42."""
from train_bridge import main

if __name__ == "__main__":
    main((43, 44, 45, 46))
