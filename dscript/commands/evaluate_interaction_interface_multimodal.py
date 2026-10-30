"""Evaluate independent ESM2/ProtT5/Raygun interface checkpoints."""
import argparse
import json
import time
from pathlib import Path
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, accuracy_score
from . import train_interaction_interface_multimodal as training
# Alias for checkpoints written by python -m training (pickled under __main__).
from .train_interaction_interface_multimodal import ConfiguredModelInteraction
from ..pooled_embedding_store import PooledEmbeddingStore
from ..parallel_embedding_loader import LazyEmbeddingStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Trusted full-model checkpoint from multimodal training')
    parser.add_argument('--test', required=True)
    parser.add_argument('--embedding', required=True)
    parser.add_argument('--pooled-cache', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--interface-map-dir')
    parser.add_argument('--interface-map-max-samples', type=int, default=5)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    model = torch.load(args.model, map_location=device, weights_only=False).to(device).eval()
    model.use_cuda = device.type == 'cuda'
    training._POOLED_STORE = PooledEmbeddingStore(args.pooled_cache)
    data = pd.read_csv(args.test, sep='\t', header=None, names=['protein0', 'protein1', 'label'])
    ids = set(data.protein0) | set(data.protein1)
    training._POOLED_STORE.validate_ids(ids)
    embeddings = LazyEmbeddingStore(args.embedding, ids)
    logits = []
    inference_start = time.perf_counter()
    with torch.inference_mode():
        for row_index, row in enumerate(data.itertuples(index=False)):
            value = training.predict_interaction(model, [row.protein0], [row.protein1], embeddings, model.use_cuda)
            logits.append(value.item())
            if args.interface_map_dir and row_index < args.interface_map_max_samples:
                from ..models.interaction_interface_multimodal import InteractionInputs
                from .evaluate_res_bidirect_att_contact_interface import _export_maps
                z0 = embeddings[row.protein0].to(device)
                z1 = embeddings[row.protein1].to(device)
                if z0.ndim == 2:
                    z0 = z0.unsqueeze(0)
                if z1.ndim == 2:
                    z1 = z1.unsqueeze(0)
                result = model.explain_interface(InteractionInputs(
                    z0, z1, pooled0=training._POOLED_STORE.get(row.protein0),
                    pooled1=training._POOLED_STORE.get(row.protein1)))
                _export_maps(result, Path(args.interface_map_dir), row_index,
                             row.protein0, row.protein1, z0.shape[1], z1.shape[1])
    inference_seconds = time.perf_counter() - inference_start
    probs = torch.sigmoid(torch.tensor(logits)).numpy()
    metrics = dict(aupr=float(average_precision_score(data.label, probs)),
                   auroc=float(roc_auc_score(data.label, probs)) if data.label.nunique() == 2 else None,
                   accuracy=float(accuracy_score(data.label, probs >= 0.5)),
                   n=len(data))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data['logit'] = logits
    data['probability'] = probs
    data.to_csv(str(output) + '.predictions.tsv', sep='\t', index=False)
    Path(str(output) + '.metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    from .evaluate_res import log_eval_metrics
    log_eval_metrics(
        labels=data.label.to_numpy(), logits=data.logit.to_numpy(),
        out_path_prefix=str(output), threshold=0.5, split_name='test',
        inference_seconds=inference_seconds,
    )
    report = Path(str(output) + '_metrics.txt').read_text()
    Path(str(output) + '.metrics.txt').write_text(report)
    print(report, end='')
    from .evaluate_res import plot_eval_predictions
    plot_eval_predictions(data.label.to_numpy(), probs, str(output))


if __name__ == '__main__':
    main()
