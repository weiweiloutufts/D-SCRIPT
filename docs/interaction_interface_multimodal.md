# Independent multimodal interface model

This model copies the interaction_interface baseline into independent model and
training modules. The original model, trainer, and launchers are unchanged.

The map branch preserves the eight ESM2 residue-interaction channels. Per-protein
pooled ProtT5 (1024) and Raygun (1280) vectors pass through separate learned
Linear/LayerNorm/Tanh projections (default dimension 32). Their protein-pair outer
products supply two additional channels. All channels are pooled to the classifier
grid before the map encoder. These two new channels have learned-feature axes;
they are not residue contact maps.

The feature branch retains the baseline features and concatenates addition and
multiplication features from projected pooled ESM2 (1280), ProtT5, and Raygun
vectors. The same projection for each source is shared between the two proteins.
Predictions average both protein orders as in the baseline. The frozen cache is
read from embeddings/milasol_bernett/proteins using manifest.json; the Milasol
pair-level soluble_latent is not used.

Train from the repository root:

```bash
sbatch bash/train_interaction_interface_multimodal_bernett.sh
```

Defaults follow bash/train_interaction_interface_bernett.sh, including seed 22
and six interface transformer layers. POOLED_CACHE and POOLED_DIM can override
the cache location and projection dimension. Results use a separate
results/bernett_interaction_interface_multimodal directory.

Evaluate the default training run:

```bash
sbatch bash/test_interaction_interface_multimodal_bernett.sh
```

For another run, pass its checkpoint with MODEL through the sbatch environment.
Evaluation writes test_bernett/ under the checkpoint's directory: predictions TSV,
metrics TXT/JSON, precision-recall/ROC/prediction-distribution PNGs, and five
sample interface explanations (PNG, NPZ, and location TSV). Explanations describe
the residue-attention interface branch, not the pooled-vector map axes.

Run the focused tests with the dscript environment:

```bash
OMP_NUM_THREADS=2 python tests/test_interaction_interface_multimodal.py
```
