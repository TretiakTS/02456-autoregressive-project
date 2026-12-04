import csv
from pathlib import Path

import torch
from protgen.models.gru_label_dropout import GRU_dropout
from protgen.models.sampling import sample_gru_free_guidance

ROOT = Path(__file__).resolve().parents[3] #move upwords 3 times
CHECKPOINT_PATH = ROOT / "results" / "gru_dropout_lr0.001_h128_l2.pt"


def generate(guidance_weight, output_path, num_sequences=100):
    model = GRU_dropout(
        vocab_size=23,
        embed_dim=8,
        hidden_size=128,
        hidden_layer=2
    )
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    target_family = 1
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["sequence", "guidance_weight"])
        for w in guidance_weight:
            print(f"Generating proteins with guidance weight: {w}")
            proteins = sample_gru_free_guidance(model, num_sequences=num_sequences, target_family=target_family, w=w) #get num_sequences protein
            print("generated proteins:", len(proteins))
            print("protein lengths:", [len(p) for p in proteins]) #see lenght each protein
            for protein in proteins:
                writer.writerow([protein, w])


if __name__ == "__main__":
    guidance_weight = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] #different guidance weight
    generate(guidance_weight, ROOT / "results" / "sequences" / "gru_cfg_samples.csv") #save in cvs

