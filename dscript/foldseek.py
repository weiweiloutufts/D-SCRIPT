import biotite.structure as struc
import biotite.structure.alphabet as alphabet
import biotite.structure.io as strucio
import torch
from loguru import logger

from .utils import log

from dataclasses import dataclass


@dataclass
class Foldseek3diContext:
    allow_foldseek: bool = False
    allow_backbone3di: bool = False

    fold_record: dict = None
    fold_vocab: dict = None

    backbone_record: dict = None
    backbone_vocab: dict = None


fold_vocab = {
    "D": 0,
    "P": 1,
    "V": 2,
    "Q": 3,
    "A": 4,
    "W": 5,
    "K": 6,
    "E": 7,
    "I": 8,
    "T": 9,
    "L": 10,
    "F": 11,
    "G": 12,
    "S": 13,
    "M": 14,
    "H": 15,
    "C": 16,
    "R": 17,
    "Y": 18,
    "N": 19,
    "X": 20,
}


def build_backbone_vocab(size=12):
    """
    Build a reduced amino-acid vocabulary mapping for backbone modeling.

    This function selects the first `size` amino acids from a fixed alphabet
    (`"ACDEFGHIKLMPQNRSTVWY"`) and returns a dictionary mapping each selected
    amino acid to its corresponding value in `fold_vocab`. The backbone
    sequence generation script uses "H" as invalid residue replacement.

    :param size: Number of amino acids to include from the start of the
                 alphabet. Must be between 1 and 20.
    :type size: int, optional
    :returns: A dictionary mapping each selected amino-acid letter in range to
              an index.
    :rtype: dict
    :raises ValueError: If `size` is less than 1 or greater than the number
                        of amino acids in the alphabet (20).
    """

    aa_alphabet = "ACDEFGHIKLMNPQRSTVWY"
    if size < 1 or size > len(aa_alphabet):
        raise ValueError(f"Size must be between 1 and {len(aa_alphabet)}")
    letters = aa_alphabet[:size]
    vocab = {aa: i for i, aa in enumerate(letters)}
    return vocab


def load_3di_records(fasta_path):
    """
    {protein_id => 3Di sequence} from a FASTA file, keyed by the first
    whitespace-separated word of each header, so headers such as
    ">A0A024RBG1 ALPHAFOLD MONOMER V2.0 PREDICTION ..." match embedding names.
    """
    from .fasta import parse_dict

    records = {}
    for header, seq in parse_dict(fasta_path).items():
        name = header.split()[0] if header.strip() else header
        if name in records and records[name] != seq:
            logger.warning(f"Duplicate 3Di record {name} in {fasta_path}; keeping the first")
            continue
        records[name] = seq
    return records


_warned_length_mismatch = set()


def get_foldseek_onehot(n0, size_n0, fold_record, fold_vocab):
    """
    fold_record is just a dictionary {ensembl_gene_name => foldseek_sequence}

    Proteins without a record, or whose record length differs from the
    embedding length (e.g. a different isoform or a truncated embedding),
    get an all-zero encoding.
    """
    fold_seq = fold_record.get(n0)
    if fold_seq is not None and len(fold_seq) != size_n0:
        if n0 not in _warned_length_mismatch:
            _warned_length_mismatch.add(n0)
            logger.warning(
                f"3Di length {len(fold_seq)} != embedding length {size_n0} for {n0}; "
                "using a zero 3Di encoding"
            )
        fold_seq = None
    if fold_seq is None:
        return torch.zeros(size_n0, len(fold_vocab), dtype=torch.float32)
    assert all(a in fold_vocab for a in fold_seq)
    index = torch.tensor([fold_vocab[a] for a in fold_seq], dtype=torch.long)
    return torch.nn.functional.one_hot(index, len(fold_vocab)).float()


def get_3di_sequences(pdb_files: list[str]):
    """
    Extract 3Di sequences from PDB/mmCIF files using biotite.structure.alphabet.to_3di(atoms).
    Returns a dict {basename: SeqRecord}.

    At this time, this function will only extract a 3Di sequence for the first chain in each PDB file.
    If you need to extract multiple chains, you will need to modify this function. This is to maintain
    consistent naming support with the rest of D-SCRIPT training and inference scripts, as the current
    requirement is that pdb file names match fasta header names.
    """
    seq_records = {}
    for pdb_path in pdb_files:
        basename = str(pdb_path).split("/")[-1].split(".")[0]
        try:
            atoms = strucio.load_structure(str(pdb_path))
            atoms = atoms[struc.filter_amino_acids(atoms)]
            chains = sorted(list(set(atoms.chain_id)))
            first_chain = chains[0]
            chain_atoms = atoms[atoms.chain_id == first_chain]
            if len(chain_atoms) == 0:
                logger.warning(f"No atoms found for chain {first_chain} in {pdb_path}")
            seq_3di, idx = alphabet.to_3di(chain_atoms)
            seq_records[basename] = str(seq_3di[0]).upper()
        except Exception as e:
            log(f"Error processing {pdb_path}: {e}")
            continue
    return seq_records
