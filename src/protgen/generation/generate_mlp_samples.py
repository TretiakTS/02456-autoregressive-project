from pathlib import Path

import torch

from protgen.metrics import write_sequences
from protgen.metrics.sequences import is_valid
from protgen.models.mlp import MLP
from protgen.models.sampling import sample, sequences_to_strings


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(context_size=3).to(device)
    model.load_state_dict(torch.load(root / "results" / "mlp.pt", map_location=device, weights_only=True))
    sequences = sequences_to_strings(sample(model, 256, device=device))
    if len(sequences) != 256 or not all(map(is_valid, sequences)):
        raise ValueError("Expected 256 valid MLP sequences")
    write_sequences(root / "results" / "sequences" / "mlp_samples.csv", [{"sequence": sequence} for sequence in sequences])