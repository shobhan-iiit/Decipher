#!/usr/bin/env python3
"""
Main entry point for Task 3 Error Correction.
Run this from the A33 root or from within the task3/ directory.

Usage:
    python task3/main.py task3_bilstm --mode evaluate
    python task3/main.py task3_ssm --mode evaluate
"""

import argparse
import os
import sys

# Add root directory to sys.path to resolve 'task3' package
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

# Add TASK1 to sys.path to resolve 'src.task1'
# This handles local structure: root/TASK1/src
task1_dir = os.path.join(root_dir, "TASK1")
if os.path.exists(task1_dir):
    sys.path.insert(0, task1_dir)

# Handle Kaggle flat structure: root/src
# If the user copied TASK1/src directly to the root, we add root to path (already done)
# but we ensures that 'src' is also directly importable if needed.
if os.path.exists(os.path.join(root_dir, "src")):
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)

# Now imports from src.task3 and src should work
from . import pipeline

def main():
    parser = argparse.ArgumentParser(description="Task 3: Error Correction Pipeline")
    subparsers = parser.add_subparsers(dest="task", required=True)

    # task3_bilstm
    bilstm_parser = subparsers.add_parser("task3_bilstm", help="Run BiLSTM error correction")
    bilstm_parser.add_argument("--config", type=str, default="TASK1/config/task3/bilstm.yaml", help="Path to config")
    bilstm_parser.add_argument("--mode", type=str, choices=["train", "evaluate", "both"], default="evaluate", help="Mode")

    # task3_ssm
    ssm_parser = subparsers.add_parser("task3_ssm", help="Run SSM error correction")
    ssm_parser.add_argument("--config", type=str, default="TASK1/config/task3/ssm.yaml", help="Path to config")
    ssm_parser.add_argument("--mode", type=str, choices=["train", "evaluate", "both"], default="evaluate", help="Mode")

    # task1_lstm (decryption only on Task 3 noisy files)
    dec_parser = subparsers.add_parser("task1_lstm", help="Run Task 1 LSTM decryption only (baseline)")
    dec_parser.add_argument("--config", type=str, default="TASK1/config/task3/bilstm.yaml", help="Path to config")
    dec_parser.add_argument("--mode", type=str, choices=["evaluate"], default="evaluate", help="Mode")

    args = parser.parse_args()

    # Resolve config path relative to root if needed
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(root_dir, config_path)

    if not os.path.exists(config_path):
        print(f"Error: Config file not found at {config_path}")
        sys.exit(1)

    # Call the pipeline main function
    pipeline.main(config_path=config_path, mode=args.mode, task_name=args.task)

if __name__ == "__main__":
    main()
