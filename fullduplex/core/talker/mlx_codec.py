"""MLX waveform decoder for Apple GPUs."""

import mlx.core as mx
import numpy as np
import torch


def _array(tensor):
    return mx.array(tensor.detach().float().cpu().numpy())


def supports(decoder):
    """True for the causal HiFi-GAN layout that MlxDecoder reproduces."""
    from nemo.collections.common.parts.utils import ClampActivation, HalfSnake
    from nemo.collections.tts.modules import audio_codec_modules as nemo

    if type(decoder) is not nemo.CausalHiFiGANDecoder:
        return False
    clamp = decoder.out_activation
    return (
        type(clamp) is ClampActivation
        and (clamp.min_value, clamp.max_value) == (-1.0, 1.0)
        and all(
            type(m.activation) is HalfSnake
            for m in decoder.modules()
            if type(m) is nemo.CodecActivation
        )
        and all(
            m.conv.groups == 1
            and m.conv.stride == (1,)
            and m.conv.bias is not None
            and m.extra_pad_mode == "constant"
            and type(m.activation) is torch.nn.Identity
            for m in decoder.modules()
            if type(m) is nemo.CausalConv1dNorm
        )
        and all(
            m.conv.in_channels == 2 * m.conv.out_channels
            and m.conv.groups == m.conv.out_channels
            and m.conv.bias is not None
            and m.padding_left == 0
            and type(m.activation) is torch.nn.Identity
            for m in decoder.up_sample_conv_layers
        )
    )


class MlxDecoder(torch.nn.Module):
    """Drop-in audio_decoder of a NeMo codec for one unpadded sequence. Returns CPU tensors."""

    def __init__(self, decoder):
        super().__init__()
        self.rates = [int(rate) for rate in decoder.up_sample_rates]
        self.pre_conv = self._conv(decoder.pre_conv)
        self.stages = [
            (
                self._alpha(activation),
                self._upsample(upsample),
                [
                    [
                        (
                            self._alpha(unit.input_activation),
                            self._conv(unit.input_conv),
                            self._alpha(unit.skip_activation),
                            self._conv(unit.skip_conv),
                        )
                        for unit in block.res_blocks
                    ]
                    for block in layer.res_blocks
                ],
            )
            for activation, upsample, layer in zip(
                decoder.activations,
                decoder.up_sample_conv_layers,
                decoder.res_layers,
                strict=True,
            )
        ]
        self.post_alpha = self._alpha(decoder.post_activation)
        self.post_conv = self._conv(decoder.post_conv)
        mx.eval(self.pre_conv, self.stages, self.post_alpha, self.post_conv)
        self._compiled = mx.compile(self._decode)
        # Process-wide. Each input length leaves its own buffers in the cache, up to 18 GB
        # in one dialogue. Decoding slows down below 2 GiB.
        mx.set_cache_limit(3 * 1024**3)

    # MLX convolutions take (batch, time, channels) inputs and (out, kernel, in) weights.

    @staticmethod
    def _conv(layer):
        conv = layer.conv
        weight = _array(conv.weight).transpose(0, 2, 1)
        return weight, _array(conv.bias), conv.dilation[0], int(layer.padding_total)

    @staticmethod
    def _upsample(layer):
        conv = layer.conv
        weight = _array(conv.weight).reshape(conv.out_channels, 2, -1).transpose(0, 2, 1)
        return weight, _array(conv.bias)

    @staticmethod
    def _alpha(activation):
        return _array(activation.activation.snake_act.alpha).transpose(0, 2, 1)

    def forward(self, inputs, input_len):
        audio = self._compiled(_array(inputs).transpose(0, 2, 1))
        audio = torch.from_numpy(np.array(audio))
        return audio, torch.tensor([audio.shape[1]])

    def _decode(self, x):
        x = _causal_conv(x, *self.pre_conv)
        for rate, (alpha, (weight, bias), blocks) in zip(self.rates, self.stages, strict=True):
            length = x.shape[1] * rate
            x = _half_snake(x, alpha)
            x = mx.conv_transpose1d(x, weight, stride=rate, groups=weight.shape[0])
            x = x[:, :length] + bias
            outputs = []
            for units in blocks:
                y = x
                for input_alpha, input_conv, skip_alpha, skip_conv in units:
                    z = _causal_conv(_half_snake(y, input_alpha), *input_conv)
                    y = y + _causal_conv(_half_snake(z, skip_alpha), *skip_conv)
                outputs.append(y)
            x = sum(outputs) / len(outputs)
        x = _causal_conv(_half_snake(x, self.post_alpha), *self.post_conv)
        return mx.clip(x, -1.0, 1.0)[..., 0]


def _causal_conv(x, weight, bias, dilation, padding):
    x = mx.pad(x, [(0, 0), (padding, 0), (0, 0)])
    return mx.conv1d(x, weight, dilation=dilation) + bias


def _half_snake(x, alpha):
    channels = alpha.shape[-1]
    snake, rest = x[..., :channels], x[..., channels:]
    snake = snake + mx.square(mx.sin(alpha * snake)) / (alpha + 1e-9)
    return mx.concatenate([snake, mx.where(rest > 0, rest, 0.01 * rest)], axis=-1)
