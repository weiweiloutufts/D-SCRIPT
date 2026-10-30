"""Read frozen per-protein pooled ESM2, ProtT5 and Raygun embeddings."""
import json
from functools import lru_cache
from pathlib import Path
import torch


class PooledEmbeddingStore:
    dimensions = {"esm": 1280, "prot": 1024, "ray": 1280}

    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root / "manifest.json").read_text())["proteins"]

    def validate_ids(self, ids):
        missing = set(map(str, ids)) - self.index.keys()
        if missing:
            raise ValueError(f"Missing pooled embeddings: {sorted(missing)[:10]}")
        for protein in ids:
            self.get(str(protein))

    @lru_cache(maxsize=4096)
    def get(self, protein):
        protein = str(protein)
        if protein not in self.index:
            raise KeyError(f"Missing pooled embeddings: {protein}")
        record = torch.load(self.root / "proteins" / self.index[protein],
                            map_location="cpu", weights_only=True)
        if str(record["protein_id"]) != protein:
            raise ValueError(f"Protein cache identity mismatch: {protein}")
        result = {}
        for name, dim in self.dimensions.items():
            value = record[name]
            if value.shape != (dim,) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid {name} pooled vector for {protein}")
            result[name] = value.detach().float().unsqueeze(0)
        return result
