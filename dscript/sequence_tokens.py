import torch

from .alphabets import Uniprot21


AA_ALPHABET = Uniprot21()
AA_VOCAB_SIZE = len(AA_ALPHABET) + 1


def encode_sequence(seq: str) -> torch.Tensor:
    encoded = AA_ALPHABET.encode(seq.upper().encode("utf-8")).astype("int64") + 1
    return torch.from_numpy(encoded)


def encode_sequence_for_name(records: dict[str, str] | None, name: str):
    if records is None:
        return None
    if name not in records:
        raise KeyError(f"Raw sequence FASTA is missing protein {name}")
    return encode_sequence(records[name]).unsqueeze(0)
