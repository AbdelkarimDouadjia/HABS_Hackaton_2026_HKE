"""Inference-only torchlibrosa0.0.4 interface, using every published frontend weight.

Convolution, reflect padding and power-to-dB operations follow the retained
MIT upstream source. No librosa import or package changes are required.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class STFT(nn.Module):
    def __init__(self, n_fft=1024, hop_length=320):
        super().__init__()
        self.n_fft, self.hop_length = n_fft, hop_length
        self.conv_real = nn.Conv1d(1, n_fft // 2 + 1, n_fft, stride=hop_length, bias=False)
        self.conv_imag = nn.Conv1d(1, n_fft // 2 + 1, n_fft, stride=hop_length, bias=False)
        # These initial values are independently checkable; strict checkpoint loading replaces them.
        n = np.arange(n_fft)
        window = .5 - .5 * np.cos(2 * np.pi * n / n_fft)
        bank = np.exp(-2j * np.pi * np.outer(np.arange(n_fft // 2 + 1), n) / n_fft) * window
        with torch.no_grad():
            self.conv_real.weight.copy_(torch.from_numpy(bank.real[:, None].astype('float32')))
            self.conv_imag.weight.copy_(torch.from_numpy(bank.imag[:, None].astype('float32')))
        self.requires_grad_(False)

    def forward(self, values):
        values = F.pad(values[:, None, :], (self.n_fft // 2, self.n_fft // 2), mode='reflect')
        real, imag = self.conv_real(values), self.conv_imag(values)
        return real[:, None].transpose(2, 3), imag[:, None].transpose(2, 3)


class Spectrogram(nn.Module):
    def __init__(self, n_fft, hop_length, win_length, window, center, pad_mode, freeze_parameters):
        super().__init__()
        if (n_fft, hop_length, win_length, window, center, pad_mode, freeze_parameters) != (1024, 320, 1024, 'hann', True, 'reflect', True):
            raise ValueError('Only the published32kCNN14 preprocessing is implemented')
        self.stft = STFT(n_fft, hop_length)

    def forward(self, values):
        real, imag = self.stft(values)
        return real ** 2 + imag ** 2


class LogmelFilterBank(nn.Module):
    def __init__(self, sr, n_fft, n_mels, fmin, fmax, ref, amin, top_db, freeze_parameters):
        super().__init__()
        if (sr, n_fft, n_mels, fmin, fmax, ref, amin, top_db, freeze_parameters) != (32000, 1024, 64, 50, 14000, 1., 1e-10, None, True):
            raise ValueError('Only the published32kCNN14 logmel configuration is implemented')
        # The actual published librosa filter bank is restored by strict state loading.
        self.melW = nn.Parameter(torch.zeros(n_fft // 2 + 1, n_mels), requires_grad=False)

    def forward(self, power):
        return 10. * torch.log10(torch.clamp(power @ self.melW, min=1e-10, max=np.inf))


class SpecAugmentation(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, values):
        raise RuntimeError('Training augmentation is prohibited for this frozen encoder')


def do_mixup(*args):
    raise RuntimeError('Training mixup is prohibited for this frozen encoder')
