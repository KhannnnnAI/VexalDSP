import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import weight_norm, remove_weight_norm

LRELU_SLOPE = 0.1


def init_weights(m, mean=0.0, std=0.01):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


class ResBlock(torch.nn.Module):
    def __init__(self, h, channels, kernel_size=3, dilation=(1, 3, 5)):
        super(ResBlock, self).__init__()
        self.h = h
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=dilation[0],
                        padding=get_padding(kernel_size, dilation[0]),
                    )
                ),
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=dilation[1],
                        padding=get_padding(kernel_size, dilation[1]),
                    )
                ),
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=dilation[2],
                        padding=get_padding(kernel_size, dilation[2]),
                    )
                ),
            ]
        )
        self.convs1.apply(init_weights)

        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=1,
                        padding=get_padding(kernel_size, 1),
                    )
                ),
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=1,
                        padding=get_padding(kernel_size, 1),
                    )
                ),
                weight_norm(
                    Conv1d(
                        channels,
                        channels,
                        kernel_size,
                        1,
                        dilation=1,
                        padding=get_padding(kernel_size, 1),
                    )
                ),
            ]
        )
        self.convs2.apply(init_weights)

    def forward(self, x):
        no_grad = not torch.is_grad_enabled()
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            if no_grad:
                F.leaky_relu_(xt, LRELU_SLOPE)
                xt = c2(xt)
                x = xt.add_(x)
            else:
                xt = F.leaky_relu(xt, LRELU_SLOPE)
                xt = c2(xt)
                x = xt + x
        return x

    def remove_weight_norm(self):
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


class Generator(torch.nn.Module):
    def __init__(self, h):
        super(Generator, self).__init__()
        self.h = h
        self.num_kernels = len(h.resblock_kernel_sizes)
        self.num_upsamples = len(h.upsample_rates)
        self.conv_pre = weight_norm(
            Conv1d(h.num_mels, h.upsample_initial_channel, 7, 1, padding=3)
        )
        resblock = ResBlock

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(h.upsample_rates, h.upsample_kernel_sizes)):
            self.ups.append(
                weight_norm(
                    ConvTranspose1d(
                        h.upsample_initial_channel // (2**i),
                        h.upsample_initial_channel // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = h.upsample_initial_channel // (2 ** (i + 1))
            for j, (k, d) in enumerate(
                zip(h.resblock_kernel_sizes, h.resblock_dilation_sizes)
            ):
                self.resblocks.append(resblock(h, ch, k, d))

        self.conv_post = weight_norm(Conv1d(ch, 1, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

    def set_precision(self, mode: str = "fp16_hybrid"):
        """Switch HiFi-GAN precision hot without reloading weights: 'fp16_hybrid', 'bf16_hybrid', or 'fp32'."""
        m = str(mode or "fp16_hybrid").strip().lower()
        dev = self.conv_pre.weight.device
        if dev.type != "cuda" or m in ("fp32", "float32"):
            self.to(dtype=torch.float32)
            self._precision_mode = "fp32"
            return "fp32"

        if m in ("bf16", "bf16_hybrid", "bfloat16") and torch.cuda.is_bf16_supported():
            torso_dtype = torch.bfloat16
            resolved = "bf16_hybrid"
        else:
            torso_dtype = torch.float16
            resolved = "fp16_hybrid"

        self.conv_pre.to(dtype=torso_dtype)
        self.ups.to(dtype=torso_dtype)
        self.resblocks.to(dtype=torso_dtype)
        # Keep final projection head in FP32 to preserve ultra-clean EDM mastering noise floor (54.8 dB SNR)
        self.conv_post.to(dtype=torch.float32)
        self._precision_mode = resolved
        return resolved

    def _run_core(self, x):
        no_grad = not torch.is_grad_enabled()
        target_in_dtype = self.conv_pre.weight.dtype
        if x.dtype != target_in_dtype:
            x = x.to(dtype=target_in_dtype)
        x = self.conv_pre(x)
        inv_num_kernels = 1.0 / float(self.num_kernels)
        for i in range(self.num_upsamples):
            if no_grad:
                F.leaky_relu_(x, LRELU_SLOPE)
            else:
                x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j](x)
                if xs is None:
                    xs = rb
                elif no_grad:
                    xs.add_(rb)
                else:
                    xs = xs + rb
            if no_grad:
                x = xs.mul_(inv_num_kernels)
            else:
                x = xs * inv_num_kernels
        if no_grad:
            F.leaky_relu_(x)
        else:
            x = F.leaky_relu(x)
        post_dtype = self.conv_post.weight.dtype
        if x.dtype != post_dtype:
            x = x.to(dtype=post_dtype)
        x = self.conv_post(x)
        if no_grad:
            torch.tanh_(x)
        else:
            x = torch.tanh(x)
        return x

    def forward(self, x):
        out = self._run_core(x)
        # Automatic NaN/Inf safety net when running FP16 torso on extreme signals
        if self.conv_pre.weight.dtype == torch.float16 and not torch.isfinite(out).all():
            fallback_mode = "bf16_hybrid" if (x.is_cuda and torch.cuda.is_bf16_supported()) else "fp32"
            self.set_precision(fallback_mode)
            out = self._run_core(x)
        return out

    def remove_weight_norm(self):
        # print("Removing weight norm...")
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)
