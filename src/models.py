"""Ten 12-lead ECG classifiers (9 PyTorch deep models + XGBoost).

Input: (B, 12, 1000) z-normalised at 100 Hz. Output: (B, 5) logits.
Every non-linearity is its own nn.Module instance (required by Captum's DeepLIFT).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES, N_LEADS, SEQ_LEN = 5, 12, 1000


def cbr(cin, cout, k, stride=1, dil=1):
    """Conv1d -> BatchNorm1d -> ReLU with same-length padding."""
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, stride=stride, padding=dil * (k - 1) // 2, dilation=dil, bias=False),
        nn.BatchNorm1d(cout),
        nn.ReLU(),
    )


class FCN(nn.Module):
    """Fully convolutional network (Wang et al., 2017)."""

    def __init__(self, nc=N_CLASSES, cin=N_LEADS):
        super().__init__()
        self.features = nn.Sequential(cbr(cin, 128, 8), cbr(128, 256, 5), cbr(256, 128, 3))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, nc)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))


class XResBlock(nn.Module):
    def __init__(self, cin, mid, stride=1, k=5, expansion=4):
        super().__init__()
        cout = mid * expansion
        self.convs = nn.Sequential(
            nn.Conv1d(cin, mid, 1, bias=False), nn.BatchNorm1d(mid), nn.ReLU(),
            nn.Conv1d(mid, mid, k, stride=stride, padding=k // 2, bias=False), nn.BatchNorm1d(mid), nn.ReLU(),
            nn.Conv1d(mid, cout, 1, bias=False), nn.BatchNorm1d(cout),
        )
        nn.init.zeros_(self.convs[-1].weight)
        idp = []
        if stride != 1:
            idp.append(nn.AvgPool1d(2, ceil_mode=True))
        if cin != cout:
            idp += [nn.Conv1d(cin, cout, 1, bias=False), nn.BatchNorm1d(cout)]
        self.idpath = nn.Sequential(*idp)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.convs(x) + self.idpath(x))


class XResNet1d(nn.Module):
    """Bottleneck XResNet-50 for 1-D signals (He et al., 2019; Strodthoff et al., 2021), half width."""

    def __init__(self, nc=N_CLASSES, cin=N_LEADS, layers=(3, 4, 6, 3), widths=(32, 64, 128, 256), k=5):
        super().__init__()
        self.stem = nn.Sequential(cbr(cin, 32, k, stride=2), cbr(32, 32, k), cbr(32, 64, k), nn.MaxPool1d(3, 2, 1))
        blocks, c = [], 64
        for i, (n, w) in enumerate(zip(layers, widths)):
            for j in range(n):
                blocks.append(XResBlock(c, w, stride=2 if (i > 0 and j == 0) else 1, k=k))
                c = w * 4
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(c, nc)

    def forward(self, x):
        return self.fc(self.drop(self.pool(self.blocks(self.stem(x))).flatten(1)))


class InceptionModule(nn.Module):
    def __init__(self, cin, nf=32, ks=(39, 19, 9), bottleneck=32):
        super().__init__()
        self.bottleneck = nn.Conv1d(cin, bottleneck, 1, bias=False)
        self.convs = nn.ModuleList([nn.Conv1d(bottleneck, nf, k, padding=k // 2, bias=False) for k in ks])
        self.mp = nn.MaxPool1d(3, 1, 1)
        self.mpconv = nn.Conv1d(cin, nf, 1, bias=False)
        self.bn = nn.BatchNorm1d(nf * (len(ks) + 1))
        self.act = nn.ReLU()

    def forward(self, x):
        b = self.bottleneck(x)
        return self.act(self.bn(torch.cat([c(b) for c in self.convs] + [self.mpconv(self.mp(x))], 1)))


class InceptionTime(nn.Module):
    """InceptionTime (Ismail Fawaz et al., 2020): 6 modules, kernels 39/19/9, residual every 3."""

    def __init__(self, nc=N_CLASSES, cin=N_LEADS, depth=6, nf=32):
        super().__init__()
        c_out = nf * 4
        self.mods, self.shortcuts, self.acts = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c, res_c = cin, cin
        for d in range(depth):
            self.mods.append(InceptionModule(c, nf))
            c = c_out
            if d % 3 == 2:
                self.shortcuts.append(nn.Sequential(nn.Conv1d(res_c, c_out, 1, bias=False), nn.BatchNorm1d(c_out)))
                self.acts.append(nn.ReLU())
                res_c = c_out
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(c_out, nc)

    def forward(self, x):
        res, k = x, 0
        for d, m in enumerate(self.mods):
            x = m(x)
            if d % 3 == 2:
                x = self.acts[k](x + self.shortcuts[k](res))
                res, k = x, k + 1
        return self.fc(self.pool(x).flatten(1))


class TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, dil, p=0.1):
        super().__init__()
        pad = dil * (k - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=pad, dilation=dil, bias=False), nn.BatchNorm1d(cout), nn.ReLU(),
            nn.Dropout(p),
            nn.Conv1d(cout, cout, k, padding=pad, dilation=dil, bias=False), nn.BatchNorm1d(cout),
        )
        self.down = nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.net(x) + self.down(x))


class TCN(nn.Module):
    """Non-causal temporal convolutional network (Bai et al., 2018); dilations 1..64, RF ~15 s."""

    def __init__(self, nc=N_CLASSES, cin=N_LEADS, ch=64, levels=7, k=7):
        super().__init__()
        blocks, c = [], cin
        for i in range(levels):
            blocks.append(TCNBlock(c, ch, k, 2 ** i))
            c = ch
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(ch, nc)

    def forward(self, x):
        return self.fc(self.pool(self.blocks(x)).flatten(1))


class _Branch(nn.Module):
    def __init__(self, cin, ch, ks, dils, nc):
        super().__init__()
        layers, c = [], cin
        for k, d in zip(ks, dils):
            layers.append(cbr(c, ch, k, dil=d))
            c = ch
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(ch, nc)

    def forward(self, x):
        return self.fc(self.pool(self.body(x)).flatten(1))


class XECGArch(nn.Module):
    """Dual-branch network in the spirit of xECGArch (Goettling et al., 2024)."""

    def __init__(self, nc=N_CLASSES, cin=N_LEADS, ch=64, w_short=1.0, w_long=1.2675):
        super().__init__()
        self.short = _Branch(cin, ch, [7] * 8 + [13], [1] * 9, nc)
        self.long = _Branch(cin, ch, [7] * 9, [1, 2, 4, 8, 16, 32, 64, 32, 8], nc)
        self.w = (w_short, w_long)
        self._branch_logits = None

    def forward(self, x):
        zs, zl = self.short(x), self.long(x)
        if self.training:
            self._branch_logits = (zs, zl)
        return (self.w[0] * zs + self.w[1] * zl) / (self.w[0] + self.w[1])

    def aux_loss(self, y):
        zs, zl = self._branch_logits
        return 0.5 * (
            F.binary_cross_entropy_with_logits(zs.float(), y)
            + F.binary_cross_entropy_with_logits(zl.float(), y)
        )


class CNNBiLSTM(nn.Module):
    """Convolutional front end (downsampling x8) + bidirectional LSTM (after Madan et al., 2022)."""

    def __init__(self, nc=N_CLASSES, cin=N_LEADS, hidden=64):
        super().__init__()
        self.cnn = nn.Sequential(
            cbr(cin, 64, 7), nn.MaxPool1d(2),
            cbr(64, 64, 7), nn.MaxPool1d(2),
            cbr(64, 128, 5), nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(4 * hidden, nc)

    def forward(self, x):
        h, _ = self.lstm(self.cnn(x).transpose(1, 2))
        return self.fc(self.drop(torch.cat([h.mean(1), h.amax(1)], 1)))


class STFTFrontEnd(nn.Module):
    """Differentiable per-lead log-power STFT, so that every attribution reaches the raw signal."""

    def __init__(self, n_fft=64, hop=8):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer('window', torch.hann_window(n_fft), persistent=False)

    def forward(self, x):
        B, C, T = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = torch.stft(
                x.float().reshape(B * C, T),
                n_fft=self.n_fft,
                hop_length=self.hop,
                window=self.window.float(),
                center=True,
                return_complex=True,
            )
            s = torch.log(z.real ** 2 + z.imag ** 2 + 1e-4)
        return s.reshape(B, C, s.shape[-2], s.shape[-1])


def cbr2d(cin, cout, k=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class STFTCNN2D(nn.Module):
    """STFT spectrogram + 2-D CNN (after Huang et al., 2019), 12 leads as input channels."""

    def __init__(self, nc=N_CLASSES, cin=N_LEADS):
        super().__init__()
        self.stft = STFTFrontEnd()
        self.norm = nn.BatchNorm2d(cin)
        self.cnn = nn.Sequential(cbr2d(cin, 32), cbr2d(32, 64), cbr2d(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, nc)

    def forward(self, x):
        return self.fc(self.drop(self.pool(self.cnn(self.norm(self.stft(x)))).flatten(1)))


class _AttnBlock(nn.Module):
    def __init__(self, d, h, ff, p=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))
        self.drop1, self.drop2 = nn.Dropout(p), nn.Dropout(p)
        self.store, self.att = False, None

    def forward(self, x):
        h = self.ln1(x)
        a, w = self.attn(h, h, h, need_weights=self.store, average_attn_weights=True)
        if self.store:
            self.att = w.detach()
        x = x + self.drop1(a)
        return x + self.drop2(self.mlp(self.ln2(x)))


class SATransformerAE(nn.Module):
    """Lead-wise patch Transformer with auxiliary masked-reconstruction loss (after Shah et al., 2025)."""

    def __init__(self, nc=N_CLASSES, leads=N_LEADS, T=SEQ_LEN, patch=25, d=128, heads=8, depth=4, ff=512,
                 mask_ratio=0.25, lam=0.1):
        super().__init__()
        self.leads, self.patch, self.P = leads, patch, T // patch
        self.mask_ratio, self.lam = mask_ratio, lam
        self.embed = nn.Linear(patch, d)
        self.lead_emb = nn.Parameter(torch.zeros(1, leads, 1, d))
        self.pos_emb = nn.Parameter(torch.zeros(1, 1, self.P, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, 1, d))
        for p in (self.lead_emb, self.pos_emb, self.cls, self.mask_tok):
            nn.init.trunc_normal_(p, std=0.02)
        self.blocks = nn.ModuleList([_AttnBlock(d, heads, ff) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, nc)
        self.dec = nn.Linear(d, patch)
        self._aux = None

    def set_store_attention(self, flag):
        for b in self.blocks:
            b.store, b.att = flag, None

    def forward(self, x):
        B, C, T = x.shape
        p = x[:, :, :self.P * self.patch].reshape(B, C, self.P, self.patch)
        e = self.embed(p)
        m = None
        if self.training and self.mask_ratio > 0:
            m = torch.rand(B, C, self.P, 1, device=x.device) < self.mask_ratio
            e = torch.where(m, self.mask_tok.to(e.dtype), e)
        e = (e + self.lead_emb + self.pos_emb).reshape(B, C * self.P, -1)
        z = torch.cat([self.cls.expand(B, -1, -1).to(e.dtype), e], 1)
        for blk in self.blocks:
            z = blk(z)
        z = self.norm(z)
        if self.training:
            rec = self.dec(z[:, 1:]).reshape(B, C, self.P, self.patch)
            err = ((rec.float() - p.float()) ** 2).mean(-1, keepdim=True)
            self._aux = self.lam * ((err * m).sum() / m.sum().clamp(min=1) if m is not None else err.mean())
        return self.head(z[:, 0])

    def aux_loss(self, y):
        return self._aux


class ProtoECG1D(nn.Module):
    """Simplified 1-D prototype network (after Chen et al., 2019; Sethi et al., 2025)."""
    is_proto = True

    def __init__(self, nc=N_CLASSES, cin=N_LEADS, ppc=6, d=64):
        super().__init__()
        self.nc, self.ppc, self.d, self.stride, self.rf = nc, ppc, d, 8, 74
        self.encoder = nn.Sequential(
            cbr(cin, 64, 7), nn.MaxPool1d(2),
            cbr(64, 64, 7), nn.MaxPool1d(2),
            cbr(64, 128, 5), nn.MaxPool1d(2),
            cbr(128, 128, 5),
            nn.Conv1d(128, d, 1), nn.Sigmoid(),
        )
        self.n_protos = nc * ppc
        self.protos = nn.Parameter(torch.rand(self.n_protos, d))
        self.register_buffer('proto_class', torch.arange(nc).repeat_interleave(ppc), persistent=False)
        self.last = nn.Linear(self.n_protos, nc, bias=False)
        ident = F.one_hot(self.proto_class, nc).float().t()
        with torch.no_grad():
            self.last.weight.copy_(ident - 0.5 * (1 - ident))
        self._min_d = None

    def distances(self, f):
        with torch.autocast(device_type=f.device.type, enabled=False):
            f, pr = f.float(), self.protos.float()
            d = (f ** 2).sum(1)[:, None, :] - 2 * torch.einsum('bdl,pd->bpl', f, pr) + (pr ** 2).sum(1)[None, :, None]
        return F.relu(d)

    def similarities(self, x):
        md = self.distances(self.encoder(x)).amin(-1)
        if self.training:
            self._min_d = md
        return torch.log((md + 1) / (md + 1e-4))

    def forward(self, x):
        return self.last(self.similarities(x))

    def off_class_mask(self):
        return 1 - F.one_hot(self.proto_class, self.nc).float().t()

    def aux_loss(self, y):
        md = self._min_d.reshape(-1, self.nc, self.ppc).amin(-1)
        pos = y.float()
        neg = 1 - pos
        clst = (md * pos).sum() / pos.sum().clamp(min=1)
        sep = (md * neg).sum() / neg.sum().clamp(min=1)
        l1 = (self.last.weight * self.off_class_mask()).abs().sum()
        return 0.8 * clst - 0.08 * sep + 1e-4 * l1


TORCH_MODELS = {
    'fcn_wang': FCN,
    'xresnet1d50': XResNet1d,
    'inceptiontime': InceptionTime,
    'tcn': TCN,
    'xecgarch': XECGArch,
    'cnn_bilstm': CNNBiLSTM,
    'stft_cnn2d': STFTCNN2D,
    'sa_transformer_ae': SATransformerAE,
    'protoecg1d': ProtoECG1D,
}
MODEL_NAMES = list(TORCH_MODELS) + ['xgb_features']
DISPLAY_NAMES = {
    'fcn_wang': 'FCN',
    'xresnet1d50': 'XResNet1d-50',
    'inceptiontime': 'InceptionTime',
    'tcn': 'TCN',
    'xecgarch': 'xECGArch-style',
    'cnn_bilstm': 'CNN-BiLSTM',
    'stft_cnn2d': 'STFT-2D-CNN',
    'sa_transformer_ae': 'SA-Transformer-AE',
    'protoecg1d': 'ProtoECG-1D',
    'xgb_features': 'XGBoost-feat.',
}
ORIGIN = {
    'fcn_wang': 'new', 'xresnet1d50': 'new', 'tcn': 'new', 'xgb_features': 'new',
    'inceptiontime': 'prior', 'xecgarch': 'prior', 'cnn_bilstm': 'prior',
    'stft_cnn2d': 'prior', 'sa_transformer_ae': 'prior', 'protoecg1d': 'prior',
}

# Models where Captum DeepLIFT falls back to standard gradients on unsupported layers
DEEPLIFT_FALLBACK_MODELS = {
    'sa_transformer_ae': 'full fallback (GELU/LayerNorm/MultiheadAttention -> identical to GradxInput)',
    'cnn_bilstm': 'partial fallback (nn.LSTM)',
    'stft_cnn2d': 'partial fallback (torch.stft/log)',
}

TRAIN_CFG = {
    'default': dict(epochs=40, bs=128, lr=1e-3, wd=1e-2, patience=10, clip=1.0, amp=True),
    'sa_transformer_ae': dict(lr=3e-4, wd=5e-2),  # Note: wd=5e-2 for Transformer
    'protoecg1d': dict(last_epochs=5),
}


def train_config(name, **overrides):
    cfg = dict(TRAIN_CFG['default'])
    cfg.update(TRAIN_CFG.get(name, {}))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def build_model(name):
    return TORCH_MODELS[name]()


def count_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))
