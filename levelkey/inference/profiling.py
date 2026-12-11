"""Actual forward MAC accounting (Conv/Linear/attention) for inference receipts."""
from collections import defaultdict

import numpy as np
import torch


class WorkCounter:
    """Counts Conv/Linear and both attention matmuls, including padded work.

    Does not count normalization, activations, positional math, indexing,
    interpolation, softmax, backward or optimizer operations; not total FLOPs.
    """
    def __init__(self, model):
        self.counts = defaultdict(int)
        self.handles = []
        self.attentions = [m for m in model.modules() if hasattr(m, 'attention_macs')]
        self.before = [m.attention_macs for m in self.attentions]
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d):
                def conv(layer, args, out):
                    self.counts['conv_macs'] += out.numel() * (layer.in_channels // layer.groups) * np.prod(layer.kernel_size).item()
                self.handles.append(module.register_forward_hook(conv))
            elif isinstance(module, torch.nn.Linear):
                def linear(layer, args, out):
                    self.counts['linear_macs'] += out.numel() * layer.in_features
                self.handles.append(module.register_forward_hook(linear))

    def finish(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        values = dict(self.counts)
        values['attention_matmul_macs'] = sum(m.attention_macs - n for m, n in zip(self.attentions, self.before))
        values['total_counted_macs'] = sum(values.values())
        return values


class ConvCounter:
    """Per-top-level-module Conv2d MACs of real forwards (frozen A at deployment)."""
    def __init__(self, model):
        self.macs, self.encoder_batches, self.handles = defaultdict(int), [], []
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                def hook(layer, inputs, output, name=name):
                    self.macs[name.split('.')[0]] += output.numel()*(layer.in_channels//layer.groups)*layer.kernel_size[0]*layer.kernel_size[1]
                    if name == 'encoders.0.0':
                        self.encoder_batches.append(len(inputs[0]))
                self.handles.append(module.register_forward_hook(hook))

    def close(self):
        for handle in self.handles:
            handle.remove()
