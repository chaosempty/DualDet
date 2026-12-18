"""v5 Dual-Tower Second-Order Temporal & First-Frame Anchor Adapter (VoVa-D3Adapter).

Unifies four key principles to simultaneously achieve high Fake Recall and >=95.5% Real Specificity:
  1. D3 (Zheng et al., ICCV'25): Second-order temporal acceleration & curvature on FROZEN pretrained Vo
     (100% immune to ViF-CoT-4K training-set compression/chroma shortcuts).
  2. Deep-VRM (ICML'26): Dual-stream temporal reasoning across frozen semantic Vo and forensic Va,
     including explicit cross-tower velocity divergence (1 - cos(vel_Vo, vel_Va)).
  3. CoCoDetect (CVPR'26): Supervised contrastive temporal embedding + Real-Safe Asymmetric Uncertainty Gate
     that protects high-confidence Real MLLM predictions (s_base < -5.5) from false-positive overrides.
  4. Skyra (CVPR'26 Eq. 3): Asymmetric Real-FP Margin Loss penalizing false alarms on Real videos.
"""
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent)); import _bootstrap  # noqa: E402,F401
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def temporal_stats(curve: torch.Tensor) -> torch.Tensor:
    """Summarize a 1D temporal curve (B, L) into 5 scale-stable statistics."""
    mean = curve.mean(dim=-1)
    std = curve.std(dim=-1, unbiased=False)
    mx = curve.amax(dim=-1)
    q90 = torch.quantile(curve, 0.90, dim=-1)
    rms = curve.pow(2).mean(dim=-1).add(1e-12).sqrt()
    return torch.stack([mean, std, mx, q90, rms], dim=-1)


class TowerTemporalExtractor(nn.Module):
    """Projects (B, T, N, D) onto unit hypersphere and extracts pure multi-scale 1st/2nd/anchor descriptors."""

    def __init__(
        self,
        in_dim: int = 3584,
        proj_dim: int = 128,
        topk_ratio: float = 0.20,
        use_second_order: bool = True,
        use_anchor: bool = True,
    ):
        super().__init__()
        self.topk_ratio = topk_ratio
        self.use_second_order = use_second_order
        self.use_anchor = use_anchor

        self.ln = nn.LayerNorm(in_dim)
        self.down = nn.Linear(in_dim, proj_dim, bias=False)
        nn.init.orthogonal_(self.down.weight)

        # Per spatial-pooled quantity we keep: topk, global_avg, concentration (top - avg) where informative
        n_curves = 3  # speed: top, avg, conc -> 15
        if use_second_order:
            n_curves += 7  # acc(top,avg,conc), dspeed(top), curv(top,avg,conc) -> 35
        if use_anchor:
            n_curves += 3  # anc(top,avg,conc) -> 15 + 4 directional slope stats = 19
        self.out_dim = n_curves * 5 + (4 if use_anchor else 0)

    def _pool_multi(self, m: torch.Tensor):
        """m: (B, L, N) -> top (B, L), avg (B, L), conc (B, L)."""
        n = m.shape[-1]
        k = max(1, round(self.topk_ratio * n))
        top = m.topk(k, dim=-1).values.mean(dim=-1)
        avg = m.mean(dim=-1)
        return top, avg, top - avg

    def forward_projected(self, v: torch.Tensor, perm: torch.Tensor = None) -> torch.Tensor:
        u = F.normalize(self.down(self.ln(v.float())), p=2, dim=-1, eps=1e-6)
        if perm is not None:
            if perm.dim() == 1:
                u = u[:, perm]
            else:
                idx = perm[:, :, None, None].expand(-1, -1, v.shape[2], u.shape[-1])
                u = torch.gather(u, 1, idx)
        return u

    def extract_from_u(self, u: torch.Tensor):
        vel = u[:, 1:] - u[:, :-1]  # (B, T-1, N, d)
        speed = vel.norm(dim=-1)    # (B, T-1, N)
        sp_top, sp_avg, sp_conc = self._pool_multi(speed)
        feats = [temporal_stats(sp_top), temporal_stats(sp_avg), temporal_stats(sp_conc)]

        if self.use_second_order:
            acc_vec = u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]
            acc = acc_vec.norm(dim=-1)
            dspeed = (speed[:, 1:] - speed[:, :-1]).abs()

            cos_turn = F.cosine_similarity(vel[:, 1:], vel[:, :-1], dim=-1, eps=1e-6)
            motion_gate = (0.5 * (speed[:, 1:] + speed[:, :-1])).clamp(max=1.0)
            curv = motion_gate * (1.0 - cos_turn)

            acc_top, acc_avg, acc_conc = self._pool_multi(acc)
            dsp_top, _, _ = self._pool_multi(dspeed)
            curv_top, curv_avg, curv_conc = self._pool_multi(curv)
            feats.extend([
                temporal_stats(acc_top),
                temporal_stats(acc_avg),
                temporal_stats(acc_conc),
                temporal_stats(dsp_top),
                temporal_stats(curv_top),
                temporal_stats(curv_avg),
                temporal_stats(curv_conc),
            ])

        if self.use_anchor:
            anc = (1.0 - (u[:, 1:] * u[:, :1]).sum(dim=-1)).clamp(min=0.0)
            anc_top, anc_avg, anc_conc = self._pool_multi(anc)
            d_anc = anc_top[:, 1:] - anc_top[:, :-1]
            tau = torch.linspace(-1.0, 1.0, anc_top.shape[-1], device=u.device, dtype=u.dtype)
            slope = (anc_top * tau.unsqueeze(0)).mean(dim=-1)
            end_minus_start = anc_top[:, -2:].mean(dim=-1) - anc_top[:, :2].mean(dim=-1)
            extra = torch.stack(
                [slope, end_minus_start, d_anc.mean(dim=-1), d_anc.std(dim=-1, unbiased=False)],
                dim=-1,
            )
            feats.extend([temporal_stats(anc_top), temporal_stats(anc_avg), temporal_stats(anc_conc), extra])

        return torch.cat(feats, dim=-1), vel, speed


class VoVaDebiasedD3Adapter(nn.Module):
    """Dual-Tower (Vo frozen semantic + Va forensic) Debiased Second-Order Temporal Adapter."""

    def __init__(
        self,
        in_dim: int = 3584,
        proj_dim: int = 128,
        hidden_dim: int = 128,
        mode: str = "vova",  # 'vova', 'vo_only', 'va_only'
        topk_ratio: float = 0.20,
        use_second_order: bool = True,
        use_anchor: bool = True,
        use_gate: bool = True,
        gate_low: float = -5.5,
        gate_high: float = 3.5,
        gate_temp: float = 1.5,
        max_delta: float = 8.0,
    ):
        super().__init__()
        assert mode in ("vova", "vo_only", "va_only")
        self.mode = mode
        self.use_gate = use_gate
        self.gate_low = gate_low
        self.gate_high = gate_high
        self.gate_temp = gate_temp
        self.max_delta = max_delta

        self.vo_ext = (
            TowerTemporalExtractor(in_dim, proj_dim, topk_ratio, use_second_order, use_anchor)
            if mode in ("vova", "vo_only")
            else None
        )
        self.va_ext = (
            TowerTemporalExtractor(in_dim, proj_dim, topk_ratio, use_second_order, use_anchor)
            if mode in ("vova", "va_only")
            else None
        )

        feat_dim = 0
        if self.vo_ext is not None:
            feat_dim += self.vo_ext.out_dim
        if self.va_ext is not None:
            feat_dim += self.va_ext.out_dim
        if mode == "vova":
            feat_dim += 10  # Cross-tower velocity & speed divergence (top + avg * 5 stats)
        self.feat_dim = feat_dim

        self.feat_norm = nn.BatchNorm1d(feat_dim, eps=1e-5, momentum=0.05)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.cls_head = nn.Linear(hidden_dim, 1)
        self.con_head = nn.Linear(hidden_dim, 64)

        # Zero-init cls_head so initial s_final == s_base exactly
        nn.init.zeros_(self.cls_head.weight)
        nn.init.zeros_(self.cls_head.bias)

    def gate_weight(self, s_base: torch.Tensor) -> torch.Tensor:
        if not self.use_gate:
            return torch.ones_like(s_base)
        low_w = torch.sigmoid((s_base - self.gate_low) / self.gate_temp)
        high_w = torch.sigmoid((self.gate_high - s_base) / self.gate_temp)
        return low_w * high_w

    def extract_descriptors(self, vo: torch.Tensor, va: torch.Tensor, perm: torch.Tensor = None) -> torch.Tensor:
        parts = []
        vel_vo = sp_vo = vel_va = sp_va = None
        if self.vo_ext is not None:
            u_o = self.vo_ext.forward_projected(vo, perm=perm)
            f_o, vel_vo, sp_vo = self.vo_ext.extract_from_u(u_o)
            parts.append(f_o)
        if self.va_ext is not None:
            u_a = self.va_ext.forward_projected(va, perm=perm)
            f_a, vel_va, sp_va = self.va_ext.extract_from_u(u_a)
            parts.append(f_a)
        if self.mode == "vova":
            # Cross-tower velocity direction divergence gated by motion magnitude (0 on static frames!)
            cos_oa = F.cosine_similarity(vel_vo, vel_va, dim=-1, eps=1e-6)
            mg = (0.5 * (sp_vo + sp_va)).clamp(max=1.0)
            div = mg * (1.0 - cos_oa)  # (B, T-1, N)
            k = max(1, round(0.20 * div.shape[-1]))
            div_top = div.topk(k, dim=-1).values.mean(dim=-1)
            div_avg = div.mean(dim=-1)
            parts.extend([temporal_stats(div_top), temporal_stats(div_avg)])
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        vo: torch.Tensor,
        va: torch.Tensor,
        s_base: torch.Tensor = None,
        perm: torch.Tensor = None,
    ):
        ref = vo if vo is not None else va
        single = ref.dim() == 3
        if single:
            if vo is not None:
                vo = vo.unsqueeze(0)
            if va is not None:
                va = va.unsqueeze(0)
            if s_base is not None and s_base.dim() == 0:
                s_base = s_base.unsqueeze(0)

        desc = self.extract_descriptors(vo, va, perm=perm)
        normed = F.batch_norm(
            desc,
            self.feat_norm.running_mean,
            self.feat_norm.running_var,
            self.feat_norm.weight,
            self.feat_norm.bias,
            training=(self.training and desc.shape[0] > 1),
            eps=self.feat_norm.eps,
        )
        h = self.mlp(normed)
        z_raw = self.cls_head(h).squeeze(-1)
        # Smoothly bound adapter residual magnitude so extreme outliers cannot blow up specificity
        z_temp = self.max_delta * torch.tanh(z_raw / self.max_delta)
        con_emb = F.normalize(self.con_head(h), p=2, dim=-1, eps=1e-6)

        if s_base is None:
            gate = torch.ones_like(z_temp)
            s_final = z_temp
        else:
            s_base = s_base.float()
            gate = self.gate_weight(s_base)
            s_final = s_base + gate * z_temp

        if single:
            return dict(
                z_temp=z_temp.squeeze(0),
                z_raw=z_raw.squeeze(0),
                s_final=s_final.squeeze(0),
                gate=gate.squeeze(0),
                con_emb=con_emb.squeeze(0),
            )
        return dict(z_temp=z_temp, z_raw=z_raw, s_final=s_final, gate=gate, con_emb=con_emb)


def asymmetric_detection_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    fp_weight: float = 0.6,
    real_margin: float = 0.8,
) -> torch.Tensor:
    """BCE + Skyra-style asymmetric false-positive margin penalty on Real videos (label == 0)."""
    y = labels.float()
    bce = F.binary_cross_entropy_with_logits(logits, y)
    if fp_weight <= 0.0:
        return bce
    real_mask = 1.0 - y
    fp_pen = (real_mask * F.softplus(logits + real_margin)).sum() / real_mask.sum().clamp(min=1.0)
    return bce + fp_weight * fp_pen


def supcon_loss(con_emb: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    bsz = con_emb.shape[0]
    if bsz < 4:
        return con_emb.new_tensor(0.0)
    sim = torch.matmul(con_emb, con_emb.T) / temperature
    eye = torch.eye(bsz, device=con_emb.device, dtype=torch.bool)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    if not pos_mask.any():
        return con_emb.new_tensor(0.0)
    sim = sim - sim.masked_fill(eye, -1e9).amax(dim=-1, keepdim=True).detach()
    exp_sim = torch.exp(sim).masked_fill(eye, 0.0)
    log_prob = sim - torch.log(exp_sim.sum(dim=-1, keepdim=True) + 1e-8)
    pos_cnt = pos_mask.sum(dim=-1).clamp(min=1)
    loss_per = -(log_prob.masked_fill(~pos_mask, 0.0).sum(dim=-1) / pos_cnt)
    valid = pos_mask.any(dim=-1)
    return loss_per[valid].mean()


def _run_self_tests():
    torch.manual_seed(42)
    m = VoVaDebiasedD3Adapter(in_dim=256, proj_dim=64, hidden_dim=64)
    m.eval()

    # 1. Zero-init parity
    vo = torch.randn(2, 16, 48, 256)
    va = torch.randn(2, 16, 48, 256)
    sb = torch.tensor([-7.5, 1.2])
    out0 = m(vo, va, sb)
    assert torch.allclose(out0["s_final"], sb, atol=1e-6)
    assert float(out0["gate"][0]) < 0.25 and float(out0["gate"][1]) > 0.70, f"Gate check: {out0['gate']}"

    # 2. Constant-video invariance (zero static sharpness/chroma leak!)
    f_o = torch.randn(1, 1, 48, 256).repeat(1, 16, 1, 1) * 8.0
    f_a = torch.randn(1, 1, 48, 256).repeat(1, 16, 1, 1) * 8.0
    desc_static = m.extract_descriptors(f_o, f_a)
    assert desc_static.abs().max().item() < 1e-5, f"Static leak: {desc_static.abs().max().item()}"

    # 3. Order sensitivity on monotonic drift
    base = torch.randn(1, 1, 48, 256)
    dir_v = torch.randn(1, 1, 48, 256)
    t_lin = torch.linspace(0, 2.0, 16).view(1, 16, 1, 1)
    drift_o = base + t_lin * dir_v + 0.03 * torch.randn(1, 16, 48, 256)
    drift_a = base + 1.3 * t_lin * dir_v + 0.05 * torch.randn(1, 16, 48, 256)
    d_ord = m.extract_descriptors(drift_o, drift_a)
    perm = torch.tensor([15, 0, 14, 1, 13, 2, 12, 3, 11, 4, 10, 5, 9, 6, 8, 7])
    d_shuf = m.extract_descriptors(drift_o, drift_a, perm=perm)
    diff = (d_ord - d_shuf).abs().max().item()
    assert diff > 1e-2

    m_full = VoVaDebiasedD3Adapter(in_dim=3584, proj_dim=128, hidden_dim=128)
    n_p = sum(p.numel() for p in m_full.parameters())
    print(f"ALL V5 ADAPTER CHECKS PASSED | feat_dim={m_full.feat_dim} | params@3584={n_p:,} | order_diff={diff:.4f}")


if __name__ == "__main__":
    _run_self_tests()
