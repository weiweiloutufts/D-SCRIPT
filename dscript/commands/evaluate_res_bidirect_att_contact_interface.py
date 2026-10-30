"""Evaluate a bidirectional interface-latent contact model."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..models.interaction_res_bidirect_att_contact_interface import InteractionInputs
from . import evaluate_res as _base
# Checkpoints produced with ``python -m`` pickle the configured training subclass
# as ``__main__.ConfiguredModelInteraction``.  During evaluation this module is
# ``__main__``, so expose the same class name before torch.load runs.
from .train_res_bidirect_att_contact_interface import ConfiguredModelInteraction

_base.InteractionInputs = InteractionInputs


def predict_logit(model, interaction_inputs):
    return model.map_predict(interaction_inputs)[1].view(-1).float()


EvaluateArguments = _base.EvaluateArguments


def add_args(parser):
    _base.add_args(parser)
    group = parser.add_argument_group("Interface location maps")
    group.add_argument("--interface-map-dir")
    group.add_argument("--interface-map-indices", default="")
    group.add_argument("--interface-map-max-samples", type=int, default=1)


def _residue_range(cell, cells, residues):
    start = cell * residues // cells + 1
    end = (cell + 1) * residues // cells
    return start, max(start, end)


def _export_maps(result, output_dir, row_index, protein0, protein1, length0, length1):
    output_dir.mkdir(parents=True, exist_ok=True)
    if "aligned_attention" in result:
        banks = [("interface", result["aligned_attention"])]
    else:
        # Current interface models expose one residue distribution per protein.
        # Their outer product is the corresponding joint residue-pair map.
        banks = [
            (
                "positive",
                result["positive_protein0_attention"].unsqueeze(-1)
                * result["positive_protein1_attention"].unsqueeze(-2),
            ),
            (
                "negative",
                result["negative_protein0_attention"].unsqueeze(-1)
                * result["negative_protein1_attention"].unsqueeze(-2),
            ),
        ]
    map_banks = [
        (name, value.detach().float().cpu().squeeze(0).numpy())
        for name, value in banks
    ]
    maps = np.concatenate([value for _, value in map_banks], axis=0)
    bank_names = np.concatenate(
        [np.repeat(name, value.shape[0]) for name, value in map_banks]
    )
    stem = f"row{row_index:06d}_{protein0}__{protein1}".replace("/", "_")
    np.savez_compressed(
        output_dir / f"{stem}.interface_maps.npz",
        attention=maps, bank=bank_names,
        protein0=str(protein0), protein1=str(protein1),
        original_length0=length0, original_length1=length1,
        logit=float(result["logit"].detach().reshape(-1)[0]),
    )
    with (output_dir / f"{stem}.interface_locations.tsv").open("w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow([
            "bank", "interface_token", "protein0_start", "protein0_end",
            "protein1_start", "protein1_end", "attention",
        ])
        for bank_name, bank_maps in map_banks:
            for token_index, token_map in enumerate(bank_maps):
                row, column = np.unravel_index(np.argmax(token_map), token_map.shape)
                start0, end0 = _residue_range(row, token_map.shape[0], length0)
                start1, end1 = _residue_range(column, token_map.shape[1], length1)
                writer.writerow([
                    bank_name, token_index, start0, end0, start1, end1,
                    float(token_map[row, column]),
                ])

    columns = max(value.shape[0] for _, value in map_banks)
    figure, axes = plt.subplots(
        len(map_banks), columns,
        figsize=(4 * columns, 4 * len(map_banks)), squeeze=False,
        constrained_layout=True,
    )
    for bank_index, (bank_name, bank_maps) in enumerate(map_banks):
        for token_index, axis in enumerate(axes[bank_index]):
            if token_index >= bank_maps.shape[0]:
                axis.set_visible(False)
                continue
            token_map = bank_maps[token_index]
            image = axis.imshow(
                token_map, cmap="magma", aspect="auto", origin="upper",
                extent=(1, length1, length0, 1),
            )
            axis.set_title(f"{bank_name.title()} latent {token_index}")
            axis.set_xlabel(f"{protein1} residue")
            axis.set_ylabel(f"{protein0} residue")
            figure.colorbar(image, ax=axis, shrink=0.8)
    figure.savefig(output_dir / f"{stem}.interface_maps.png", dpi=180)
    plt.close(figure)


def main(args):
    _base.InteractionInputs = InteractionInputs
    if not args.interface_map_dir:
        _base.predict_logit = predict_logit
        return _base.main(args)

    test_df = pd.read_csv(args.test, sep="\t", header=None)
    if args.interface_map_indices.strip():
        selected = {int(value.strip()) for value in args.interface_map_indices.split(",")}
    else:
        selected = set(range(min(args.interface_map_max_samples, len(test_df))))
    output_dir = Path(args.interface_map_dir)
    call_index = 0

    def predict_and_export(model, interaction_inputs):
        nonlocal call_index
        row_index = call_index
        call_index += 1
        if row_index not in selected:
            return predict_logit(model, interaction_inputs)
        result = model.explain_interface(interaction_inputs)
        row = test_df.iloc[row_index]
        _export_maps(
            result, output_dir, row_index, row.iloc[0], row.iloc[1],
            interaction_inputs.z0.shape[1], interaction_inputs.z1.shape[1],
        )
        return result["logit"].view(-1).float()

    _base.predict_logit = predict_and_export
    return _base.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    main(parser.parse_args())
