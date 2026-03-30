import argparse
import os
import sys
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

# Define task registry
REGISTRY = {
    # Task 1: Decryption
    "task1_rnn": {
        "module": "src.task1.rnn_train",
        "default_config": os.path.join("config", "task1", "rnn.yaml"),
    },
    "task1_lstm": {
        "module": "src.task1.lstm_train",
        "default_config": os.path.join("config", "task1", "lstm.yaml"),
    },
    # Task 2: Language Modeling
    "task2_ssm": {
        "module": "src.task2.main",
        "default_config": os.path.join("config", "task2", "ssm.yaml"),
    },
    "task2_bilstm": {
        "module": "src.task2.main",
        "default_config": os.path.join("config", "task2", "bilstm.yaml"),
    },
    # Task 3: Error Correction
    "task3_ssm": {
        "module": "src.task3.pipeline",
        "default_config": os.path.join("config", "task3", "ssm.yaml"),
    },
    "task3_bilstm": {
        "module": "src.task3.pipeline",
        "default_config": os.path.join("config", "task3", "bilstm.yaml"),
    },
}

def main():
    parser = argparse.ArgumentParser(description="INLP Assignment 3 - Unified Entry Point")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, info in REGISTRY.items():
        sub = subparsers.add_parser(name, help=f"Run {name}")
        sub.add_argument("--config", type=str, default=info["default_config"], help="Path to config file")
        sub.add_argument("--mode", type=str, choices=["train", "evaluate", "both"], default="evaluate", help="Run mode")

    args = parser.parse_args()

    info = REGISTRY[args.command]
    
    # Imports the corresponding module
    # Note: Using __import__ with fromlist=['main'] to get the submodule
    module_path = info["module"]
    try:
        module = __import__(module_path, fromlist=["main"])
        if hasattr(module, "main"):
            module.main(config_path=args.config, mode=args.mode)
        else:
            print(f"Error: Module {module_path} does not have a main() function.")
    except ImportError as e:
        print(f"Error importing {module_path}: {e}")
        # Help debugging imports
        print(f"sys.path: {sys.path}")

if __name__ == "__main__":
    main()
