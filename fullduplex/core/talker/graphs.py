"""Fixed-shape CUDA inference for one active conversation per runtime."""

from contextlib import contextmanager

import torch


class _Replay:
    """Inputs and outputs stay at fixed addresses and are overwritten on every replay."""

    def __init__(self, fn, *inputs):
        self.inputs = tuple(t.contiguous().clone() for t in inputs)
        stream = torch.cuda.Stream(device=inputs[0].device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = fn(*self.inputs)

    def __call__(self, *inputs):
        for target, source in zip(self.inputs, inputs, strict=True):
            target.copy_(source)
        self.graph.replay()
        return self.outputs


def move_padding_to_host(codec):
    """Spare F.pad a device sync per convolution. Returns the replaced buffers."""
    original = []
    for layer in codec.modules():
        if type(layer).__name__ == "CausalConv1dNorm":
            for name in ("padding_total", "kernel_size", "stride"):
                value = getattr(layer, name)
                if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                    original.append((layer, name, value))
                    setattr(layer, name, value.cpu())
    return original


@contextmanager
def _host_padding(decoder):
    """Padding sizes passed to F.pad must be readable without a device sync during capture."""
    original = move_padding_to_host(decoder)
    try:
        yield
    finally:
        for layer, name, value in original:
            setattr(layer, name, value)


class ConformerGraph:
    """Replay full streaming chunks of one encoder with the current session's caches."""

    def __init__(self):
        self.replay = None
        self.valid = None

    def run(self, forward, x, cache):
        if self.replay is None:
            self.replay = _Replay(forward, x, *cache)
        out, length, *next_cache = self.replay(x, *cache)
        # Valid length depends only on the fixed chunk size and subsampling.
        if self.valid is None:
            self.valid = int(length[0])
        # A single push can collect several outputs before the next stage consumes them.
        return out[:, :, : self.valid].clone(), next_cache


class DecodeGraphs:
    """Own replay buffers and KV storage across sequential conversations."""

    def __init__(self):
        self.encoder = ConformerGraph()
        self.adapter = ConformerGraph()
        self.frame = None
        self.codec = None
        self.caches = None
        self.capacity = None

    def start_session(self, talker, capacity):
        if self.capacity != capacity:
            self.frame = None
            self.caches = talker.new_caches(capacity)
            self.capacity = capacity
        else:
            trunk, branches = self.caches
            for cache in (trunk, *branches):
                cache.reset()
        return self.caches

    def step(self, talker, x, positions, offset):
        if self.frame is None:

            def forward(embeddings, indices):
                return talker.run(embeddings, self.caches, indices)

            self.frame = _Replay(forward, x, positions)
            # The warm-up forward wrote one scratch frame past the reference.
            # Replay must overwrite it at the same offset.
            talker.rewind(self.caches, offset)
        return self.frame(x, positions)

    def decode(self, codec, codes, lengths):
        embeddings = codec.dequantize(tokens=codes, tokens_len=lengths)
        if self.codec is None:

            def forward(x, length):
                return codec.decode_audio(inputs=x, input_len=length)[0]

            with _host_padding(codec.audio_decoder):
                self.codec = _Replay(forward, embeddings, lengths)
        return self.codec(embeddings, lengths)
