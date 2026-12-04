from pathlib import Path

from protgen.generation.compare_lambda_for_guiding import generate


if __name__ == "__main__":
    output_dir = Path(__file__).resolve().parents[3] / "results" / "sequences"
    generate(
        [7.0],
        output_dir / "gru_guided_lambda7_samples.csv",
        num_sequences=256,
    )