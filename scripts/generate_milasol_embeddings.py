#!/usr/bin/env python3
"""Generate Milasol-compatible protein/pair features without modifying Milasol.

Example (run from D-SCRIPT in the Milasol environment):
  python scripts/generate_milasol_embeddings.py --fasta proteins.fasta \
      --pairs train.tsv --output embeddings/milasol --cache-dir /path/to/cache

Pairs are headerless TSV: protein0, protein1, optional label. Each pair file
contains esm/prot/ray vectors and concatenated sequence tokens. Optional
--checkpoint adds a frozen, clean 64-D Milasol latent for soluble_latent.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ESM_MAX_LEN = 2000  # Milasol's ESM helper truncates longer inputs


def read_fasta(path):
    sequences = {}
    name = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            name = line[1:].split()[0]
            if name in sequences:
                raise ValueError(f'Duplicate FASTA identifier: {name}')
            sequences[name] = ''
        elif name is None:
            raise ValueError('Sequence encountered before FASTA header')
        else:
            sequences[name] += line.replace(' ', '').upper()
    if not sequences or any(not seq for seq in sequences.values()):
        raise ValueError('FASTA must contain nonempty sequences')
    return sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fasta', type=Path, required=True)
    parser.add_argument('--pairs', type=Path, help='Headerless TSV; omit to generate protein features only')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--milasol-dir', type=Path, default=Path('/cluster/home/wlou01/milasol'))
    parser.add_argument('--cache-dir', required=True, help='Milasol cache containing the local Raygun repository')
    parser.add_argument('--checkpoint', type=Path, help='Optional Milasol checkpoint for pair latent extraction')
    parser.add_argument('--resume', action='store_true', help='Reuse existing protein embeddings after validating IDs and sequences')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    sequences = read_fasta(args.fasta)
    pairs = []
    seen_pairs = set()
    if args.pairs:
        with args.pairs.open() as handle:
            for row in csv.reader(handle, delimiter='\t'):
                if not row:
                    continue
                if len(row) < 2:
                    raise ValueError('Each pair row needs at least two protein IDs')
                pair = tuple(row[:2])
                for protein in pair:
                    if protein not in sequences:
                        raise ValueError(f'Protein missing from FASTA: {protein}')
                if pair not in seen_pairs:
                    pairs.append(pair)
                    seen_pairs.add(pair)
    ids = sorted({p for pair in pairs for p in pair}) if args.pairs else sorted(sequences)
    if not ids:
        raise ValueError('No proteins selected')
    import torch
    sys.path.insert(0, str(args.milasol_dir.resolve() / 'src'))
    from milasol.data.seq_to_embeddings_new import _esm_perres_and_pooled, _raygun_from_esm, _prep_prott5
    from milasol.data.datasets_new import aa_vocab
    from transformers import T5EncoderModel, T5Tokenizer
    device = args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu or submit a GPU job')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) and not args.resume:
        raise ValueError('Output directory must be empty to avoid replacing previous embeddings')
    seqs = [sequences[p] for p in ids]
    protein_dir = args.output / 'proteins'
    cached = [protein_dir / (hashlib.sha256(protein.encode()).hexdigest() + '.pt') for protein in ids]
    if args.resume and all(path.is_file() for path in cached):
        index = dict(zip(ids, (path.name for path in cached)))
        esm, prot, ray = [], [], []
        for protein, path in zip(ids, cached):
            record = torch.load(path, map_location='cpu', weights_only=True)
            if record['protein_id'] != protein or record['sequence'] != sequences[protein]:
                raise ValueError(f'Cached protein mismatch: {protein}')
            for key, dim in [('esm', 1280), ('prot', 1024), ('ray', 1280)]:
                if record[key].shape != (dim,) or not torch.isfinite(record[key]).all():
                    raise ValueError(f'Invalid cached {key}: {protein}')
            esm.append(record['esm']); prot.append(record['prot']); ray.append(record['ray'])
        print(f'Reused {len(ids)} saved protein embeddings; skipping all PLM generation', flush=True)
    else:
        if args.resume and any(path.exists() for path in cached):
            raise ValueError('Protein cache is partial; refusing to overwrite existing files')
        # Milasol truncates ESM input beyond 2000 residues, so split longer proteins into
        # near-equal independent chunks and concatenate to retain every residue.
        chunks, owners = [], []
        for i, seq in enumerate(seqs):
            pieces = -(-len(seq) // ESM_MAX_LEN)
            size = -(-len(seq) // pieces)
            for start in range(0, len(seq), size):
                chunks.append(seq[start:start + size])
                owners.append(i)
        if len(chunks) > len(seqs):
            print(f'Chunked {len(chunks) - len(seqs)} extra ESM inputs for proteins over '
                  f'{ESM_MAX_LEN} residues', flush=True)
        # Batch size one avoids Milasol ESM helper including other sequences' padding.
        chunk_res, _ = _esm_perres_and_pooled(chunks, device=device, batch_size=1)
        grouped = [[] for _ in seqs]
        for owner, embedding, chunk in zip(owners, chunk_res, chunks):
            grouped[owner].append(embedding[:len(chunk)].float())
        per_res = [torch.cat(parts) for parts in grouped]
        assert all(len(embedding) == len(seq) for embedding, seq in zip(per_res, seqs))
        esm = [embedding.mean(0) for embedding in per_res]
        tokenizer = T5Tokenizer.from_pretrained('Rostlab/prot_t5_xl_uniref50', do_lower_case=False, cache_dir=args.cache_dir)
        model = T5EncoderModel.from_pretrained('Rostlab/prot_t5_xl_uniref50', cache_dir=args.cache_dir).to(device).eval()
        prot = []
        with torch.inference_mode():
            for seq in seqs:
                # Chunk the encoder inputs to retain every residue, excluding EOS/padding.
                chunks = []
                for start in range(0, len(seq), 1000):
                    chunk = seq[start:start + 1000]
                    enc = tokenizer(_prep_prott5([chunk]), return_tensors='pt', padding=True)
                    enc = {key: value.to(device) for key, value in enc.items()}
                    hidden = model(**enc).last_hidden_state[0, :len(chunk)]
                    chunks.append(hidden.float().cpu())
                prot.append(torch.cat(chunks).mean(0))
        del model
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
        ray = _raygun_from_esm(per_res, device=device, cache_dir=args.cache_dir)
        protein_dir = args.output / 'proteins'
        protein_dir.mkdir(exist_ok=True)
        index = {}
        for i, protein in enumerate(ids):
            filename = hashlib.sha256(protein.encode()).hexdigest() + '.pt'
            index[protein] = filename
            torch.save(dict(protein_id=protein, sequence=seqs[i], length=len(seqs[i]),
                            esm_per_residue=per_res[i], esm=esm[i], prot=prot[i],
                            ray=torch.as_tensor(ray[i]).float()), protein_dir / filename)
    positions = {protein: i for i, protein in enumerate(ids)}
    pair_index = []
    encoder = None
    if args.checkpoint:
        from milasol.models.predict_new import init_model
        # Load the standalone adapter without executing dscript/__init__.py.
        import importlib.util
        adapter_path = Path(__file__).resolve().parents[1] / 'dscript' / 'milasol_encoder.py'
        spec = importlib.util.spec_from_file_location('dscript_milasol_encoder', adapter_path)
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        FrozenMilasolEncoder = adapter.FrozenMilasolEncoder
        encoder = FrozenMilasolEncoder(init_model(str(args.checkpoint), device=device))
    pair_dir = args.output / 'pairs'
    if pairs:
        pair_dir.mkdir(exist_ok=True)
        for row, (a, b) in enumerate(pairs):
            i, j = positions[a], positions[b]
            na, nb = len(seqs[i]), len(seqs[j])
            esm_pair = (na * esm[i] + nb * esm[j]) / (na + nb)
            prot_pair = (na * prot[i] + nb * prot[j]) / (na + nb)
            tokens = torch.tensor([aa_vocab.get(aa, aa_vocab['X']) for aa in seqs[i] + seqs[j]], dtype=torch.long)
            ray_pair = (na * torch.as_tensor(ray[i]).float() +
                        nb * torch.as_tensor(ray[j]).float()) / (na + nb)
            record = dict(protein0=a, protein1=b, sequence=tokens, esm=esm_pair,
                          prot=prot_pair, ray=ray_pair)
            if encoder is not None:
                record['soluble_latent'] = encoder(*(record[key].unsqueeze(0).to(device)
                    for key in ('sequence', 'esm', 'prot', 'ray'))).squeeze(0).cpu()
            filename = f'{row:08d}.pt'
            temporary = pair_dir / (filename + '.tmp')
            torch.save(record, temporary)
            temporary.replace(pair_dir / filename)
            if (row + 1) % 1000 == 0:
                print(f'Saved {row + 1}/{len(pairs)} pairs', flush=True)
            pair_index.append(dict(protein0=a, protein1=b, file=filename))
    manifest = dict(proteins=index, pairs=pair_index, milasol_dir=str(args.milasol_dir.resolve()),
                    checkpoint=str(args.checkpoint) if args.checkpoint else None,
                    esm_pooling='residue mean, no special tokens or padding; '
                                f'independent near-equal chunks of at most {ESM_MAX_LEN} residues',
                    prot_pooling='residue mean; independent chunks of at most 1000 residues',
                    pair_pooling='ESM/ProtT5/Raygun: length-weighted mean of individually encoded protein vectors',
                    sequence_pair='protein0 followed by protein1; Milasol sequence features remain order-dependent')
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Saved {len(ids)} proteins and {len(pairs)} pairs to {args.output}')


if __name__ == '__main__':
    main()
