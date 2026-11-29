"""Transposed convolutions and STFTs as matmuls, which run any length without per-shape plans.

cuDNN builds an execution plan the first time it sees each convolution shape, and cuFFT a plan per
STFT size. Plain convolutions stay on cuDNN: the model pads every batch to one of a few lengths
(model.py), so it sees few shapes. These two are replaced:

- ConvTranspose1d: one cuBLAS matmul to [out channels x taps, T], then overlap-add of the taps by
  reshaping (the kernel zero-padded to a multiple of the stride); depthwise ones elementwise.
- STFT/iSTFT (frame.Decoder: n_fft 400, hop 100): frames by unfold and a DFT matrix, the inverse by
  a matrix and the same overlap-add, with torch.stft/istft's centering, reflect padding and window
  normalization.

`apply(model)` swaps the transposed convolutions into a loaded model in place.
"""

import math

import torch
import torch.nn.functional as F

def _overlap_add(z, stride: int):
    """z [B, C, R, stride, T]: tap block r of frame t lands at output frame t + r. Returns
    [B, C, (T + R - 1) * stride]."""
    bsz, c, r, s, t = z.shape
    out = None
    for i in range(r):
        part = F.pad(z[:, :, i], (i, r - 1 - i))  # [B, C, s, T + R - 1]
        out = part if out is None else out + part
    return out.transpose(2, 3).reshape(bsz, c, (t + r - 1) * s)


def transpose_weight(w, stride: int, groups: int):
    """ConvTranspose1d weight [C_in, O / groups, K] -> what conv_transpose1d multiplies by: the
    kernel zero-padded to a multiple of the stride, as [O * Kp, C_in] (groups == 1) or [C, Kp]
    (depthwise)."""
    in_c, out_per_group, k = w.shape
    r = math.ceil(k / stride)
    w = F.pad(w, (0, r * stride - k))
    if groups == 1:
        return w.permute(1, 2, 0).reshape(out_per_group * r * stride, in_c).contiguous()
    assert groups == in_c and out_per_group == 1, "only depthwise grouped transposed convs"
    return w[:, 0, :].contiguous()


def conv_transpose1d(x, wt, b, k: int, stride: int, padding: int, output_padding: int, groups: int):
    """F.conv_transpose1d (dilation 1) for groups == 1 or depthwise; wt from transpose_weight."""
    r = math.ceil(k / stride)
    wt = wt.to(x.dtype)
    t = x.shape[-1]
    if groups == 1:
        out_c = wt.shape[0] // (r * stride)
        z = torch.matmul(wt, x)  # [O * Kp, C] @ [B, C, T] -> [B, O * Kp, T]
    else:
        out_c = x.shape[1]
        z = x[:, :, None, :] * wt[:, :, None]  # [B, C, Kp, T]
    z = z.reshape(x.shape[0], out_c, r, stride, t)
    y = _overlap_add(z, stride)
    length = (t - 1) * stride - 2 * padding + k + output_padding
    y = y[..., padding : padding + length]
    if y.shape[-1] < length:  # output_padding past the last tap
        y = F.pad(y, (0, length - y.shape[-1]))
    if b is not None:
        y = y + b.to(y.dtype)[:, None]
    return y


class MatmulConvTranspose1d(torch.nn.ConvTranspose1d):
    """ConvTranspose1d as a matmul plus overlap-add; `_wt` is set by apply()."""

    def forward(self, x, output_size=None):
        assert output_size is None and self.dilation[0] == 1
        return conv_transpose1d(x, self._wt, self.bias, self.kernel_size[0], self.stride[0], self.padding[0],
                                self.output_padding[0], self.groups)


class MatmulSTFT(torch.nn.Module):
    """torch.stft / torch.istft (hann window, center, reflect padding, onesided) as matmuls, in fp32."""

    def __init__(self, n_fft: int, hop: int):
        super().__init__()
        assert n_fft % hop == 0
        self.n_fft, self.hop = n_fft, hop
        bins = n_fft // 2 + 1
        window = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
        n = torch.arange(n_fft, dtype=torch.float64)
        k = torch.arange(bins, dtype=torch.float64)
        angle = 2 * math.pi * n[:, None] * k[None, :] / n_fft  # [n_fft, bins]
        sin = torch.sin(angle)
        # Exactly 0 at DC and Nyquist, as an FFT gives: else atan2 sees +-1e-16 and the phase of a
        # negative real bin flips between pi and -pi.
        sin[:, 0] = 0
        if n_fft % 2 == 0:
            sin[:, -1] = 0
        # Forward: windowed frame @ [cos | -sin] -> real, imag.
        fwd = torch.cat([torch.cos(angle), -sin], dim=1) * window[:, None]
        # Inverse (irfft): bins other than DC and Nyquist count twice; then the window again.
        weight = torch.full((bins,), 2.0, dtype=torch.float64)
        weight[0] = 1
        if n_fft % 2 == 0:
            weight[-1] = 1
        inv = torch.cat([torch.cos(angle.T), -sin.T], dim=0) * (weight.repeat(2)[:, None] / n_fft)
        inv = inv * window[None, :]  # [2 * bins, n_fft]
        self.register_buffer("fwd", fwd.float(), persistent=False)
        self.register_buffer("inv", inv.float(), persistent=False)
        self.register_buffer("window_sq", (window**2).float(), persistent=False)

    @torch.autocast("cuda", enabled=False)
    def spectrum(self, x):
        """x [B, L] -> real, imaginary [B, bins, frames]."""
        pad = self.n_fft // 2
        x = F.pad(x[:, None, :].float(), (pad, pad), mode="reflect")[:, 0]
        frames = x.unfold(-1, self.n_fft, self.hop)  # [B, frames, n_fft]
        spec = torch.matmul(frames, self.fwd).transpose(1, 2)  # [B, 2 * bins, frames]
        return spec.chunk(2, dim=1)

    @torch.autocast("cuda", enabled=False)
    def transform(self, x):
        """x [B, L] -> magnitude, phase [B, bins, frames]."""
        real, imag = self.spectrum(x)
        return torch.sqrt(real * real + imag * imag), torch.atan2(imag, real)

    @torch.autocast("cuda", enabled=False)
    def inverse(self, magnitude, phase, kept=None):
        """magnitude, phase [B, bins, frames] -> [B, 1, hop * (frames - 1)]; see synthesize."""
        magnitude, phase = magnitude.float(), phase.float()
        return self.synthesize(magnitude * torch.cos(phase), magnitude * torch.sin(phase), kept)

    @torch.autocast("cuda", enabled=False)
    def synthesize(self, real, imag, kept=None):
        """real, imaginary [B, bins, frames] -> [B, 1, hop * (frames - 1)]. With kept [B, frames]
        (1 for a row's frames, 0 past its end), each row's window normalization counts only its own
        frames, as if it had been transformed alone."""
        spec = torch.cat([real.float(), imag.float()], dim=1)
        frames = torch.matmul(spec.transpose(1, 2), self.inv)  # [B, T, n_fft]
        bsz, t, _ = frames.shape
        r = self.n_fft // self.hop
        z = frames.transpose(1, 2).reshape(bsz, 1, r, self.hop, t)
        y = _overlap_add(z, self.hop)  # [B, 1, (t + r - 1) * hop]
        window_sq = self.window_sq.reshape(1, 1, r, self.hop, 1)
        if kept is None:
            env = _overlap_add(window_sq.expand(1, 1, r, self.hop, t), self.hop)
        else:  # zero past a row's end, where its samples aren't used
            env = _overlap_add(window_sq * kept.float()[:, None, None, None, :], self.hop).clamp(min=1e-8)
        pad = self.n_fft // 2
        length = self.hop * (t - 1)
        return y[..., pad : pad + length] / env[..., pad : pad + length]


def apply(model: torch.nn.Module) -> None:
    """Swap MatmulConvTranspose1d into a loaded KModel, in place, for every ConvTranspose1d. Call
    once the model is on its device and in its dtype. (frame.Decoder builds its own MatmulSTFT.)"""
    for m in model.modules():
        if type(m) is torch.nn.ConvTranspose1d:
            with torch.no_grad():
                m._wt = transpose_weight(m.weight.detach(), m.stride[0], m.groups)
            m.__class__ = MatmulConvTranspose1d
