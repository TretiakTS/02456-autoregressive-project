from importlib import import_module
from pathlib import Path


if __name__ == "__main__":
    generate = import_module("protgen.generation.generate_csv_gru_w-var").generate
    output_path = Path(__file__).resolve().parents[3] / "results" / "sequences" / "gru_cfg_w5_samples.csv"
    generate([5.0], output_path, num_sequences=256)