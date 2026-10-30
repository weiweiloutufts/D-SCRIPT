"""Frozen Milasol latent extraction without D-SCRIPT package dependencies."""
import torch
from torch import nn

class FrozenMilasolEncoder(nn.Module):
    """Wrap an initialized Milasol ProteinClassifier; return clean DAE latents.

    Supply the pair's tokenized sequence, pooled ESM, ProtT5 and Raygun inputs
    in Milasol's usual order. ESM pooling alone cannot replace the other inputs.
    The final shared-dropout output is the clean fused feature in the local
    Milasol implementation. Re-encoding it bypasses inference noise and mixup.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model.requires_grad_(False)
        self.train(False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, sequence_input, esm_input, prot_input, raygun_input):
        self.model.eval()
        fused = []
        handle = self.model.dropout.register_forward_hook(
            lambda module, args, output: fused.append(output)
        )
        try:
            self.model(sequence_input, esm_input, prot_input, raygun_input)
        finally:
            handle.remove()
        if not fused:
            raise RuntimeError("Milasol did not produce a fused dropout feature")
        return self.model.dae.encoder(fused[-1]).detach()


