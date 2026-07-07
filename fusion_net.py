"""
fusion_net.py -- the depth-fusion CNN.

Paper (Xie et al. Sec III-C): "adopts the single view depth network in SfMLearner
[Zhou et al. 2017] -- an encoder-decoder architecture with skip connections and
multi-scale prediction." SfMLearner's depth net is a DispNet, so that's what this is.

Input  : (B, in_ch, H, W)  -- the stacked channels from FusionDataset
         (7 for the "paper" variant, 9 for "ours"; first conv adapts to in_ch).
Output : list of 4 DISPARITY maps [d1 (full res), d2, d3, d4 (coarsest)] for the
         multi-scale loss. Disparity is bounded to [1/max_depth, 1/min_depth] via a
         scaled sigmoid (always positive, never explodes). depth = 1 / disp.

Why disparity output (not depth): bounded + smooth, standard for depth nets; the
training loss converts to depth and supervises in log-depth (paper Eq.5), with the
smoothness term acting on disparity (paper Eq.6).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(in_c, out_c, k, stride):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, stride, padding=(k - 1) // 2),
        nn.ReLU(inplace=True),
    )


class FusionDepthNet(nn.Module):
    def __init__(self, in_ch: int = 9, min_depth: float = 0.5, max_depth: float = 120.0):
        super().__init__()
        self.min_disp = 1.0 / max_depth
        self.max_disp = 1.0 / min_depth

        # --- encoder: 7 levels, each (conv stride2 then conv stride1), SfMLearner sizes ---
        self.cnv1 = nn.Sequential(_conv(in_ch, 32, 7, 2), _conv(32, 32, 7, 1))
        self.cnv2 = nn.Sequential(_conv(32, 64, 5, 2), _conv(64, 64, 5, 1))
        self.cnv3 = nn.Sequential(_conv(64, 128, 3, 2), _conv(128, 128, 3, 1))
        self.cnv4 = nn.Sequential(_conv(128, 256, 3, 2), _conv(256, 256, 3, 1))
        self.cnv5 = nn.Sequential(_conv(256, 512, 3, 2), _conv(512, 512, 3, 1))
        self.cnv6 = nn.Sequential(_conv(512, 512, 3, 2), _conv(512, 512, 3, 1))
        self.cnv7 = nn.Sequential(_conv(512, 512, 3, 2), _conv(512, 512, 3, 1))

        # --- decoder: upconv + skip-concat + iconv; predict disparity at 4 scales ---
        self.up7, self.i7 = _conv(512, 512, 3, 1), _conv(512 + 512, 512, 3, 1)
        self.up6, self.i6 = _conv(512, 512, 3, 1), _conv(512 + 512, 512, 3, 1)
        self.up5, self.i5 = _conv(512, 256, 3, 1), _conv(256 + 256, 256, 3, 1)
        self.up4, self.i4 = _conv(256, 128, 3, 1), _conv(128 + 128, 128, 3, 1)
        self.up3, self.i3 = _conv(128, 64, 3, 1), _conv(64 + 64 + 1, 64, 3, 1)   # +1 = disp4 up
        self.up2, self.i2 = _conv(64, 32, 3, 1), _conv(32 + 32 + 1, 32, 3, 1)    # +1 = disp3 up
        self.up1, self.i1 = _conv(32, 16, 3, 1), _conv(16 + 1, 16, 3, 1)         # +1 = disp2 up
        self.disp4 = nn.Conv2d(128, 1, 3, 1, 1)
        self.disp3 = nn.Conv2d(64, 1, 3, 1, 1)
        self.disp2 = nn.Conv2d(32, 1, 3, 1, 1)
        self.disp1 = nn.Conv2d(16, 1, 3, 1, 1)

    def _to_disp(self, head, x):
        return self.min_disp + (self.max_disp - self.min_disp) * torch.sigmoid(head(x))

    @staticmethod
    def _up_to(x, ref):
        # bilinear upsample x to ref's spatial size (robust to non-power-of-2 dims)
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        c1 = self.cnv1(x); c2 = self.cnv2(c1); c3 = self.cnv3(c2); c4 = self.cnv4(c3)
        c5 = self.cnv5(c4); c6 = self.cnv6(c5); c7 = self.cnv7(c6)

        u7 = self.up7(self._up_to(c7, c6)); i7 = self.i7(torch.cat([u7, c6], 1))
        u6 = self.up6(self._up_to(i7, c5)); i6 = self.i6(torch.cat([u6, c5], 1))
        u5 = self.up5(self._up_to(i6, c4)); i5 = self.i5(torch.cat([u5, c4], 1))
        u4 = self.up4(self._up_to(i5, c3)); i4 = self.i4(torch.cat([u4, c3], 1))
        d4 = self._to_disp(self.disp4, i4)

        u3 = self.up3(self._up_to(i4, c2))
        i3 = self.i3(torch.cat([u3, c2, self._up_to(d4, c2)], 1))
        d3 = self._to_disp(self.disp3, i3)

        u2 = self.up2(self._up_to(i3, c1))
        i2 = self.i2(torch.cat([u2, c1, self._up_to(d3, c1)], 1))
        d2 = self._to_disp(self.disp2, i2)

        u1 = self.up1(self._up_to(i2, x))
        i1 = self.i1(torch.cat([u1, self._up_to(d2, x)], 1))
        d1 = self._to_disp(self.disp1, i1)

        return [d1, d2, d3, d4]   # full-res -> coarse, all disparities (1/depth)


def disp_to_depth(disp):
    return 1.0 / disp.clamp(min=1e-6)


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for in_ch in (7, 9):
        net = FusionDepthNet(in_ch=in_ch).to(dev).eval()
        x = torch.randn(2, in_ch, 370, 1226, device=dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            outs = net(x)
        n_par = sum(p.numel() for p in net.parameters()) / 1e6
        shapes = [tuple(o.shape) for o in outs]
        mem = (torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else 0
        print(f"in_ch={in_ch}: params={n_par:.1f}M | outputs={shapes} | "
              f"depth1[min,max]=[{disp_to_depth(outs[0]).min():.1f},{disp_to_depth(outs[0]).max():.1f}]m "
              f"| peakVRAM(fwd,bs2)={mem:.2f}GB")
