#!/usr/bin/env python
# coding: utf-8
"""
v12_7c_offcenter_scene_level_curved_component_diffusion_wandb.py

v12.7c: softened sampler with off-center and edge-biased placement.

What changes vs v12.6
---------------------
1) Components are scaled up more before placement
2) Placement is explicitly off-center and spread across the canvas
3) Multiple components can be aligned along a shared drift direction
4) A scene-level curved warp is applied AFTER composing the canvas
5) Less aggressive thinning, more area preserved
6) W&B integration preserved

The main goal is to move from "tiny centered fragments" to larger,
more organic slick structures at patch scale.
"""

import json, math, time, copy, random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision

try:
    import wandb
except Exception:
    wandb = None


def seed_everything(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


@torch.no_grad()
def ema_update(ema_model, model, decay=0.999):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def resize_binary(arr: np.ndarray, size_hw):
    pil = Image.fromarray((arr > 0).astype(np.uint8) * 255, mode="L")
    pil = pil.resize((size_hw[1], size_hw[0]), resample=Image.NEAREST)
    return (np.array(pil) > 0).astype(np.uint8)


def rotate_binary(arr: np.ndarray, angle_deg: float) -> np.ndarray:
    pil = Image.fromarray((arr > 0).astype(np.uint8) * 255, mode="L")
    pil = pil.rotate(angle_deg, resample=Image.NEAREST, expand=True, fillcolor=0)
    return (np.array(pil) > 0).astype(np.uint8)


def crop_to_content(arr: np.ndarray, pad: int = 0) -> np.ndarray:
    ys, xs = np.where(arr > 0)
    if len(ys) == 0:
        return arr
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + 1 + pad)
    return arr[y0:y1, x0:x1]


def elastic_deform_binary(mask: np.ndarray, alpha=8.0, sigma=4.0) -> np.ndarray:
    h, w = mask.shape
    dx = ndi.gaussian_filter((np.random.rand(h, w) * 2 - 1), sigma=sigma, mode="reflect") * alpha
    dy = ndi.gaussian_filter((np.random.rand(h, w) * 2 - 1), sigma=sigma, mode="reflect") * alpha
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    coords = np.array([y + dy, x + dx])
    warped = ndi.map_coordinates(mask.astype(np.float32), coords, order=1, mode="reflect")
    return (warped > 0.5).astype(np.uint8)


def sobel_edges(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=x.dtype, device=x.device).view(1,1,3,3)
    ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=x.dtype, device=x.device).view(1,1,3,3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def component_stats(comp: np.ndarray):
    ys, xs = np.where(comp > 0)
    if len(ys) == 0:
        return {"area":0,"h":comp.shape[0],"w":comp.shape[1],"elongation":1.0,"fill_ratio":0.0,"pca_elongation":1.0}
    h = int(ys.max() - ys.min() + 1)
    w = int(xs.max() - xs.min() + 1)
    area = int(comp.sum())
    elong = float(max(h, w) / max(1, min(h, w)))
    fill = float(area / max(1, h * w))
    pts = np.stack([ys, xs], axis=1).astype(np.float32)
    pts = pts - pts.mean(axis=0, keepdims=True)
    if pts.shape[0] >= 3:
        cov = np.cov(pts.T)
        evals, _ = np.linalg.eigh(cov)
        evals = np.sort(np.maximum(evals, 1e-8))
        pca_elong = float(np.sqrt(evals[-1] / evals[0]))
    else:
        pca_elong = elong
    return {"area":area,"h":h,"w":w,"elongation":elong,"fill_ratio":fill,"pca_elongation":pca_elong}


def extract_components_from_masks(masks_dir: Path, min_area=30, margin=6, min_pca_elongation=2.5, max_fill_ratio=0.35, max_area=5000):
    exts = {".png",".jpg",".jpeg",".tif",".tiff"}
    comps, meta = [], []
    total_seen = 0
    for mp in sorted([p for p in masks_dir.iterdir() if p.suffix.lower() in exts]):
        m = np.array(Image.open(mp).convert("L")) > 0
        lab, n = ndi.label(m)
        if n == 0:
            continue
        objs = ndi.find_objects(lab)
        for i, slc in enumerate(objs, start=1):
            if slc is None:
                continue
            total_seen += 1
            comp = (lab[slc] == i)
            area = int(comp.sum())
            if area < min_area:
                continue
            y0, y1 = slc[0].start, slc[0].stop
            x0, x1 = slc[1].start, slc[1].stop
            comp = m[max(0, y0-margin):y1+margin, max(0, x0-margin):x1+margin].astype(np.uint8)
            st = component_stats(comp)
            st["source"] = mp.name
            if st["pca_elongation"] < min_pca_elongation:
                continue
            if st["fill_ratio"] > max_fill_ratio:
                continue
            if st["area"] > max_area:
                continue
            comps.append(comp)
            meta.append(st)
    return comps, meta, total_seen


class StrictElongatedComponentDataset(Dataset):
    def __init__(self, data_root:str, img_size:int=96, min_area:int=30, min_pca_elongation:float=2.5, max_fill_ratio:float=0.35, max_area:int=5000, compose_prob:float=0.6):
        self.root = Path(data_root)
        self.masks_dir = self.root / "masks" if (self.root / "masks").exists() else self.root
        self.img_size = img_size
        self.compose_prob = compose_prob
        self.components, self.meta, self.total_seen = extract_components_from_masks(
            self.masks_dir,
            min_area=min_area,
            min_pca_elongation=min_pca_elongation,
            max_fill_ratio=max_fill_ratio,
            max_area=max_area,
        )
        if len(self.components) == 0:
            raise RuntimeError("No valid elongated components found. Relax the morphology filters.")
        self.weights = self._make_weights()

    def _make_weights(self):
        ws = []
        for m in self.meta:
            e = m["pca_elongation"]
            fill = m["fill_ratio"]
            w = 1.0
            if e >= 4.0:
                w *= 5.0
            elif e >= 3.0:
                w *= 3.0
            else:
                w *= 1.8
            if fill < 0.22:
                w *= 2.0
            elif fill < 0.30:
                w *= 1.4
            ws.append(w)
        return np.array(ws, dtype=np.float32)

    def __len__(self):
        return len(self.components)

    def _augment_component(self, comp: np.ndarray) -> np.ndarray:
        arr = comp.copy().astype(np.uint8)
        if random.random() < 0.5:
            arr = np.fliplr(arr).copy()
        if random.random() < 0.5:
            arr = np.flipud(arr).copy()
        if random.random() < 0.8:
            arr = rotate_binary(arr, random.uniform(-60, 60))

        long_scale = random.uniform(1.2, 2.8)
        thin_scale = random.uniform(0.55, 1.05)
        if random.random() < 0.5:
            sy, sx = thin_scale, long_scale
        else:
            sy, sx = long_scale, thin_scale
        nh, nw = max(6, int(arr.shape[0] * sy)), max(6, int(arr.shape[1] * sx))
        arr = resize_binary(arr, (nh, nw))

        if random.random() < 0.35:
            arr = elastic_deform_binary(arr, alpha=random.uniform(4, 10), sigma=random.uniform(3, 6))
        if random.random() < 0.25:
            arr = ndi.binary_erosion(arr, iterations=1).astype(np.uint8)
        if random.random() < 0.10:
            arr = ndi.binary_dilation(arr, iterations=1).astype(np.uint8)
        return arr

    def __getitem__(self, idx:int):
        probs = self.weights / self.weights.sum()
        idx = int(np.random.choice(np.arange(len(self.components)), p=probs))
        comp = self._augment_component(self.components[idx])

        canvas = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        canvas = place_component_spread(canvas, comp)

        if random.random() < self.compose_prob:
            idx2 = int(np.random.choice(np.arange(len(self.components)), p=probs))
            comp2 = self._augment_component(self.components[idx2])
            canvas = place_component_spread(canvas, comp2)

        x01 = torch.from_numpy(canvas[None, ...].astype(np.float32))
        return {"mask": x01 * 2.0 - 1.0, "mask01": x01}


def cosine_beta_schedule(timesteps:int, s:float=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    ac = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = 1 - (ac[1:] / ac[:-1])
    return torch.clip(betas, 1e-5, 0.999)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim:int):
        super().__init__()
        self.dim = dim
    def forward(self, t:torch.Tensor):
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / max(half - 1, 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t[:,None] * emb[None,:]
        return torch.cat((emb.sin(), emb.cos()), dim=1)


class ResBlock(nn.Module):
    def __init__(self, in_ch:int, out_ch:int, time_dim:int):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.b1 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.SiLU())
        self.b2 = nn.Sequential(nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.SiLU())
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    def forward(self, x, t_emb):
        h = self.b1(x)
        h = h + self.mlp(t_emb)[:,:,None,None]
        h = self.b2(h)
        return h + self.skip(x)


class Down(nn.Module):
    def __init__(self, in_ch:int, out_ch:int, time_dim:int):
        super().__init__()
        self.r1 = ResBlock(in_ch, out_ch, time_dim)
        self.r2 = ResBlock(out_ch, out_ch, time_dim)
        self.down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)
    def forward(self, x, t_emb):
        x = self.r1(x, t_emb)
        x = self.r2(x, t_emb)
        return self.down(x), x


class Up(nn.Module):
    def __init__(self, in_ch:int, skip_ch:int, out_ch:int, time_dim:int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.r1 = ResBlock(out_ch + skip_ch, out_ch, time_dim)
        self.r2 = ResBlock(out_ch, out_ch, time_dim)
    def forward(self, x, skip, t_emb):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.r1(x, t_emb)
        x = self.r2(x, t_emb)
        return x


class UNetSmall(nn.Module):
    def __init__(self, in_ch:int=1, base:int=64, time_dim:int=256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim), nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)
        self.d1 = Down(base, base, time_dim)
        self.d2 = Down(base, base * 2, time_dim)
        self.d3 = Down(base * 2, base * 4, time_dim)
        self.mid1 = ResBlock(base * 4, base * 4, time_dim)
        self.mid2 = ResBlock(base * 4, base * 4, time_dim)
        self.u1 = Up(base * 4, base * 4, base * 2, time_dim)
        self.u2 = Up(base * 2, base * 2, base, time_dim)
        self.u3 = Up(base, base, base, time_dim)
        self.out = nn.Sequential(nn.Conv2d(base, base, 3, padding=1), nn.SiLU(), nn.Conv2d(base, 1, 1))
    def forward(self, x, t):
        t_emb = self.time_mlp(t.float())
        x = self.in_conv(x)
        x, s1 = self.d1(x, t_emb)
        x, s2 = self.d2(x, t_emb)
        x, s3 = self.d3(x, t_emb)
        x = self.mid1(x, t_emb)
        x = self.mid2(x, t_emb)
        x = self.u1(x, s3, t_emb)
        x = self.u2(x, s2, t_emb)
        x = self.u3(x, s1, t_emb)
        return self.out(x)


class ComponentDiffusionX0(nn.Module):
    def __init__(self, model:nn.Module, timesteps:int=64):
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)
        ac_prev = F.pad(ac[:-1], (1,0), value=1.0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", ac)
        self.register_buffer("alphas_cumprod_prev", ac_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(ac))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - ac))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer("posterior_variance", betas * (1.0 - ac_prev) / (1.0 - ac + 1e-8))

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        return self.sqrt_alphas_cumprod[t][:,None,None,None] * x0 + self.sqrt_one_minus_alphas_cumprod[t][:,None,None,None] * noise

    def predict_x0(self, x_t, t):
        return torch.tanh(self.model(x_t, t))

    def p_losses(self, x0, x01, t, lambda_bce=1.0, lambda_dice=1.0, lambda_edge=0.6):
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred_x0 = self.predict_x0(x_t, t)
        pred01 = (pred_x0 + 1.0) / 2.0
        loss_l1 = F.l1_loss(pred_x0, x0)
        pos_scale = 1.0 + 4.0 * (x01.mean(dim=(1,2,3), keepdim=True) < 0.18).float()
        bce = -(pos_scale * x01 * torch.log(pred01.clamp(1e-4, 1-1e-4)) + (1-x01) * torch.log((1-pred01).clamp(1e-4,1-1e-4)))
        loss_bce = bce.mean()
        inter = (pred01 * x01).sum(dim=(1,2,3))
        union = pred01.sum(dim=(1,2,3)) + x01.sum(dim=(1,2,3)) + 1e-6
        dice = 1.0 - (2.0 * inter / union).mean()
        loss_edge = F.l1_loss(sobel_edges(pred01), sobel_edges(x01))
        return loss_l1 + lambda_bce * loss_bce + lambda_dice * dice + lambda_edge * loss_edge

    @torch.no_grad()
    def p_sample(self, x, t):
        pred_x0 = self.predict_x0(x, t)
        betas_t = self.betas[t][:,None,None,None]
        sqrt_one_minus_ac_t = self.sqrt_one_minus_alphas_cumprod[t][:,None,None,None]
        sqrt_recip_alpha_t = self.sqrt_recip_alphas[t][:,None,None,None]
        sqrt_ac_t = self.sqrt_alphas_cumprod[t][:,None,None,None]
        pred_eps = (x - sqrt_ac_t * pred_x0) / (sqrt_one_minus_ac_t + 1e-8)
        model_mean = sqrt_recip_alpha_t * (x - betas_t * pred_eps / (sqrt_one_minus_ac_t + 1e-8))
        posterior_var_t = self.posterior_variance[t][:,None,None,None]
        nonzero = (t != 0).float()[:,None,None,None]
        noise = torch.randn_like(x)
        return model_mean + nonzero * torch.sqrt(posterior_var_t + 1e-8) * noise

    @torch.no_grad()
    def sample(self, batch_size:int, img_size:int, device, threshold=None):
        x = torch.randn(batch_size,1,img_size,img_size,device=device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t)
        x = x.clamp(-1,1)
        x01 = (x + 1.0) / 2.0
        if threshold is not None:
            x01 = (x01 > threshold).float()
        return x01


def major_axis_angle(mask: np.ndarray):
    ys, xs = np.where(mask > 0)
    if len(ys) < 3:
        return 0.0
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    pts = pts - pts.mean(axis=0, keepdims=True)
    cov = np.cov(pts.T)
    evals, evecs = np.linalg.eigh(cov)
    vec = evecs[:, np.argmax(evals)]
    return float(np.degrees(np.arctan2(vec[1], vec[0])))


def curved_directional_elongate(mask: np.ndarray, strength_range=(1.4, 2.3), thin_range=(0.85, 1.05), bend_amp_range=(2.0, 10.0), prob=0.85):
    if mask.sum() == 0 or random.random() > prob:
        return mask.astype(np.uint8)

    angle = major_axis_angle(mask)
    arr = rotate_binary(mask, -angle)

    long_scale = random.uniform(*strength_range)
    thin_scale = random.uniform(*thin_range)
    nh = max(8, int(arr.shape[0] * thin_scale))
    nw = max(8, int(arr.shape[1] * long_scale))
    arr = resize_binary(arr, (nh, nw))

    h, w = arr.shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    phase = random.uniform(0, 2 * np.pi)
    amp = random.uniform(*bend_amp_range)
    freq = random.uniform(0.8, 1.8)
    center_weight = np.exp(-((xx - (w / 2)) ** 2) / (2 * (0.28 * w + 1e-6) ** 2))
    dy = amp * np.sin((xx / max(w - 1, 1)) * np.pi * freq + phase) * center_weight
    dx = 0.12 * amp * np.sin((yy / max(h - 1, 1)) * np.pi * random.uniform(0.5, 1.5) + phase)
    coords = np.array([yy - dy, xx - dx])
    warped = ndi.map_coordinates(arr.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
    arr = (warped > 0.5).astype(np.uint8)

    if random.random() < 0.20:
        arr = ndi.binary_dilation(arr, iterations=1).astype(np.uint8)

    arr = rotate_binary(arr, angle + random.uniform(-12, 12))
    arr = crop_to_content(arr, pad=2)
    return arr.astype(np.uint8)


def cleanup_component(arr01: np.ndarray, threshold: float = 0.44, blur_sigma: float = 0.4, min_area: int = 20) -> np.ndarray:
    if blur_sigma > 0:
        arr01 = ndi.gaussian_filter(arr01.astype(np.float32), sigma=blur_sigma)
    binm = arr01 > threshold
    if random.random() < 0.18:
        binm = ndi.binary_erosion(binm, iterations=1)
    lab, n = ndi.label(binm)
    out = np.zeros_like(binm, dtype=np.uint8)
    if n == 0:
        return out
    areas = ndi.sum(binm, lab, index=np.arange(1, n + 1))
    for i, area in enumerate(areas, start=1):
        if area >= min_area:
            out[lab == i] = 1
    return out.astype(np.uint8)


def soft_directional_close(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = mask.astype(np.uint8)
    if out.sum() == 0:
        return out
    target_h, target_w = out.shape
    angle = random.uniform(-70, 70)
    arr = rotate_binary(out, -angle)
    arr = ndi.binary_dilation(arr, structure=np.ones((1, 4), dtype=np.uint8), iterations=iterations).astype(np.uint8)
    arr = ndi.binary_erosion(arr, structure=np.ones((1, 3), dtype=np.uint8), iterations=iterations).astype(np.uint8)
    arr = rotate_binary(arr, angle)
    arr = resize_binary(arr, (target_h, target_w))
    return arr.astype(np.uint8)


def place_component_spread(canvas: np.ndarray, comp: np.ndarray, anchor: Tuple[int, int] = None, jitter: int = 30) -> np.ndarray:
    ys, xs = np.where(comp > 0)
    if len(ys) == 0:
        return canvas
    h, w = canvas.shape
    comp = crop_to_content(comp, pad=1)
    ch, cw = comp.shape
    if ch >= h or cw >= w:
        scale = min((h - 6) / max(ch, 1), (w - 6) / max(cw, 1), 1.0)
        nh, nw = max(8, int(ch * scale)), max(8, int(cw * scale))
        comp = resize_binary(comp, (nh, nw))
        ch, cw = comp.shape

    if anchor is None:
        y = random.randint(0, max(0, h - ch))
        x = random.randint(0, max(0, w - cw))
    else:
        ay, ax = anchor
        y = int(np.clip(ay + random.randint(-jitter, jitter), 0, max(0, h - ch)))
        x = int(np.clip(ax + random.randint(-jitter, jitter), 0, max(0, w - cw)))

    canvas[y:y+ch, x:x+cw] = np.maximum(canvas[y:y+ch, x:x+cw], comp)
    return canvas


def build_scene_canvas_from_components(
    components: List[np.ndarray],
    canvas_size: int = 256,
    max_components: int = 6,
    bridge_prob: float = 0.45,
    bridge_iters: int = 1,
    curved_prob: float = 0.9,
    scene_warp_prob: float = 0.75,
):
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    n = random.randint(1, max_components)
    chosen = random.sample(components, k=min(n, len(components)))

    # shared scene drift direction and centerline
    drift_angle = random.uniform(-80, 80)
    drift_rad = np.deg2rad(drift_angle)
    if random.random() < 0.5:
        cx = random.randint(int(0.05 * canvas_size), int(0.95 * canvas_size))
        cy = random.randint(int(0.05 * canvas_size), int(0.95 * canvas_size))
    else:
        side = random.choice(["left", "right", "top", "bottom"])
        if side == "left":
            cx = random.randint(0, int(0.20 * canvas_size))
            cy = random.randint(0, canvas_size - 1)
        elif side == "right":
            cx = random.randint(int(0.80 * canvas_size), canvas_size - 1)
            cy = random.randint(0, canvas_size - 1)
        elif side == "top":
            cx = random.randint(0, canvas_size - 1)
            cy = random.randint(0, int(0.20 * canvas_size))
        else:
            cx = random.randint(0, canvas_size - 1)
            cy = random.randint(int(0.80 * canvas_size), canvas_size - 1)
    spacing = random.uniform(10, 20)

    for i, comp in enumerate(chosen):
        comp = curved_directional_elongate(
            comp,
            strength_range=(1.10, 1.45),
            thin_range=(0.95, 1.05),
            bend_amp_range=(1.0, 4.0),
            prob=curved_prob
        )

        # scale up more aggressively before placement
        up = random.uniform(0.95, 1.25)
        nh, nw = max(10, int(comp.shape[0] * up)), max(10, int(comp.shape[1] * up))
        comp = resize_binary(comp, (nh, nw))
        comp = rotate_binary(comp, random.uniform(-6, 6))
        comp = crop_to_content(comp, pad=1)

        t = (i - (n - 1) / 2.0) * spacing
        ax = int(cx + t * math.cos(drift_rad))
        ay = int(cy + t * math.sin(drift_rad))
        canvas = place_component_spread(canvas, comp, anchor=(ay, ax), jitter=int(spacing * 1.5))

    if random.random() < bridge_prob:
        canvas = soft_directional_close(canvas, iterations=bridge_iters)

    # scene-level curved warp: makes the whole slick drift together
    if random.random() < scene_warp_prob and canvas.sum() > 0:
        h, w = canvas.shape
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        phase = random.uniform(0, 2 * np.pi)
        amp = random.uniform(1.0, 4.0)
        freq = random.uniform(0.7, 1.5)
        dy = amp * np.sin((xx / max(w - 1, 1)) * np.pi * freq + phase)
        dx = 0.15 * amp * np.sin((yy / max(h - 1, 1)) * np.pi * random.uniform(0.6, 1.4) + phase)
        coords = np.array([yy - dy, xx - dx])
        warped = ndi.map_coordinates(canvas.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
        canvas = (warped > 0.5).astype(np.uint8)

    canvas = resize_binary(canvas, (canvas_size, canvas_size))
    return canvas.astype(np.uint8)


@dataclass
class Config:
    mode: str
    data_root: str
    out_dir: str
    ckpt: str = ''
    component_size: int = 96
    canvas_size: int = 256
    epochs: int = 800
    batch_size: int = 16
    lr: float = 2e-4
    timesteps: int = 64
    num_workers: int = 0
    base_channels: int = 64
    ema_decay: float = 0.999
    save_every: int = 100
    sample_every: int = 25
    num_sample_grid: int = 16
    num_gen: int = 1000
    threshold: float = 0.44
    min_component_area: int = 30
    min_keep_area: int = 20
    blur_before_threshold: float = 0.4
    max_components_per_canvas: int = 6
    compose_prob: float = 0.60
    min_pca_elongation: float = 2.5
    max_fill_ratio: float = 0.35
    max_area: int = 5000
    bridge_prob: float = 0.45
    bridge_iters: int = 1
    curved_prob: float = 0.90
    scene_warp_prob: float = 0.75
    seed: int = 0
    deterministic: bool = False
    wandb_project: str = ''
    wandb_entity: str = ''
    wandb_run_name: str = ''
    wandb_mode: str = 'disabled'
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'


def coverage_mean(x: torch.Tensor) -> float:
    return float((x > 0.5).float().mean().item())


@torch.no_grad()
def save_sample_grid(samples: torch.Tensor, save_path: Path, nrow: int = 4):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    grid = torchvision.utils.make_grid(samples.cpu(), nrow=nrow, normalize=True, value_range=(0,1))
    torchvision.utils.save_image(grid, str(save_path))


def train(cfg: Config):
    seed_everything(cfg.seed, cfg.deterministic)
    device = torch.device(cfg.device)
    out_dir = Path(cfg.out_dir)
    ckpt_dir = out_dir / 'checkpoints'
    sample_dir = out_dir / 'samples_components'
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    ds = StrictElongatedComponentDataset(
        cfg.data_root,
        img_size=cfg.component_size,
        min_area=cfg.min_component_area,
        min_pca_elongation=cfg.min_pca_elongation,
        max_fill_ratio=cfg.max_fill_ratio,
        max_area=cfg.max_area,
        compose_prob=cfg.compose_prob,
    )
    sampler = WeightedRandomSampler(weights=torch.from_numpy(ds.weights), num_samples=len(ds.weights), replacement=True)
    dl = DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers, pin_memory=(device.type == 'cuda'), drop_last=False)

    elongs = np.array([m['pca_elongation'] for m in ds.meta], dtype=np.float32)
    fills = np.array([m['fill_ratio'] for m in ds.meta], dtype=np.float32)
    areas = np.array([m['area'] for m in ds.meta], dtype=np.float32)
    morph_summary = {
        "total_seen_components": int(ds.total_seen),
        "kept_components": int(len(ds)),
        "elongation_mean": float(elongs.mean()),
        "elongation_median": float(np.median(elongs)),
        "fill_mean": float(fills.mean()),
        "area_mean": float(areas.mean()),
        "elongation_gt3": int((elongs >= 3.0).sum()),
        "elongation_gt4": int((elongs >= 4.0).sum()),
    }
    save_json({"morph_summary": morph_summary, "meta_preview": ds.meta[:100]}, out_dir / 'components_metadata.json')

    model = UNetSmall(in_ch=1, base=cfg.base_channels).to(device)
    diffusion = ComponentDiffusionX0(model, timesteps=cfg.timesteps).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_diffusion = ComponentDiffusionX0(ema_model, timesteps=cfg.timesteps).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    run = None
    if cfg.wandb_project and cfg.wandb_mode != 'disabled' and wandb is not None:
        run = wandb.init(project=cfg.wandb_project, entity=(cfg.wandb_entity or None), name=(cfg.wandb_run_name or None), mode=cfg.wandb_mode, config=asdict(cfg))
        run.log({f"morph/{k}": v for k, v in morph_summary.items()})

    step = 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        epoch_loss = 0.0
        for batch in dl:
            step += 1
            x = batch['mask'].to(device)
            x01 = batch['mask01'].to(device)
            t = torch.randint(0, cfg.timesteps, (x.shape[0],), device=device).long()
            loss = diffusion.p_losses(x, x01, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ema_update(ema_model, model, decay=cfg.ema_decay)
            epoch_loss += float(loss.item())
            if run is not None and step % 10 == 0:
                run.log({'train/loss': float(loss.item()), 'epoch': epoch, 'step': step})

        epoch_loss /= max(len(dl), 1)
        if run is not None:
            run.log({'epoch/loss_mean': epoch_loss, 'epoch': epoch})

        if (epoch + 1) % cfg.sample_every == 0 or epoch == 0:
            ema_diffusion.model.load_state_dict(ema_model.state_dict())
            soft = ema_diffusion.sample(cfg.num_sample_grid, cfg.component_size, device=device, threshold=None)
            hard = (soft > cfg.threshold).float()
            sp_soft = sample_dir / f'epoch_{epoch+1:04d}_soft.png'
            sp_hard = sample_dir / f'epoch_{epoch+1:04d}_hard.png'
            save_sample_grid(soft, sp_soft, nrow=int(math.sqrt(cfg.num_sample_grid)))
            save_sample_grid(hard, sp_hard, nrow=int(math.sqrt(cfg.num_sample_grid)))
            if run is not None:
                run.log({
                    'samples_components/soft_grid': wandb.Image(str(sp_soft)),
                    'samples_components/hard_grid': wandb.Image(str(sp_hard)),
                    'samples_components/coverage_mean_soft': float(soft.mean().item()),
                    'samples_components/coverage_mean_hard': coverage_mean(hard),
                    'epoch': epoch
                })

        if (epoch + 1) % cfg.save_every == 0 or (epoch + 1) == cfg.epochs:
            ckpt = {'model': model.state_dict(), 'ema_model': ema_model.state_dict(), 'cfg': asdict(cfg), 'epoch': epoch}
            torch.save(ckpt, ckpt_dir / f'componentdiff_epoch_{epoch+1:04d}.pt')
            torch.save(ckpt, ckpt_dir / 'componentdiff_last.pt')

    wall_min = (time.time() - t0) / 60.0
    save_json({"wall_time_min": wall_min, "num_components": len(ds), "morph_summary": morph_summary}, out_dir / 'train_summary.json')
    if run is not None:
        run.log({'final/wall_time_min': wall_min, 'final/num_components': len(ds)})
        run.finish()


@torch.no_grad()
def sample_only(cfg: Config):
    seed_everything(cfg.seed, cfg.deterministic)
    device = torch.device(cfg.device)
    out_dir = Path(cfg.out_dir)
    gen_dir = out_dir / 'generated_masks'
    gen_dir.mkdir(parents=True, exist_ok=True)

    if not cfg.ckpt:
        raise ValueError('--ckpt is required in sample mode')

    ckpt = torch.load(cfg.ckpt, map_location=device)
    model = UNetSmall(in_ch=1, base=cfg.base_channels).to(device)
    model.load_state_dict(ckpt['ema_model'] if 'ema_model' in ckpt else ckpt['model'])
    model.eval()
    diffusion = ComponentDiffusionX0(model, timesteps=cfg.timesteps).to(device)

    run = None
    if cfg.wandb_project and cfg.wandb_mode != 'disabled' and wandb is not None:
        run = wandb.init(project=cfg.wandb_project, entity=(cfg.wandb_entity or None), name=(cfg.wandb_run_name or None), mode=cfg.wandb_mode, config=asdict(cfg))

    sampled_components = []
    preview_components = []
    batch = 32
    need_components = max(cfg.num_gen * cfg.max_components_per_canvas, 256)
    done = 0
    while done < need_components:
        b = min(batch, need_components - done)
        soft = diffusion.sample(b, cfg.component_size, device=device, threshold=None).cpu()
        for i in range(b):
            arr = soft[i, 0].numpy()
            clean = cleanup_component(arr, threshold=cfg.threshold, blur_sigma=cfg.blur_before_threshold, min_area=cfg.min_keep_area)
            if clean.sum() > 0:
                clean = curved_directional_elongate(
            clean,
            strength_range=(1.15, 1.55),
            thin_range=(0.95, 1.05),
            bend_amp_range=(1.0, 4.0),
            prob=cfg.curved_prob
        )
                clean = crop_to_content(clean, pad=2)
                sampled_components.append(clean)
                if len(preview_components) < 16:
                    clean_prev = resize_binary(clean, (cfg.component_size, cfg.component_size))
                    preview_components.append(torch.from_numpy(clean_prev[None, ...]).float())
        done += b
        if len(sampled_components) >= need_components:
            break

    if len(sampled_components) == 0:
        raise RuntimeError('No valid sampled components were produced. Lower threshold or min_keep_area.')

    preview = []
    coverages = []
    for i in range(cfg.num_gen):
        canvas = build_scene_canvas_from_components(
            sampled_components,
            canvas_size=cfg.canvas_size,
            max_components=cfg.max_components_per_canvas,
            bridge_prob=cfg.bridge_prob,
            bridge_iters=cfg.bridge_iters,
            curved_prob=cfg.curved_prob,
            scene_warp_prob=cfg.scene_warp_prob,
        )
        Image.fromarray((canvas * 255).astype(np.uint8), mode='L').save(gen_dir / f'mask_{i:07d}.png')
        coverages.append(float(canvas.mean()))
        if len(preview) < 16:
            preview.append(torch.from_numpy(canvas[None, ...]).float())

    sp = None
    if len(preview) > 0:
        prev = torch.stack(preview, dim=0)
        sp = out_dir / 'sample_preview.png'
        save_sample_grid(prev, sp, nrow=4)

    comp_preview_path = None
    if len(preview_components) > 0:
        cp = torch.stack(preview_components, dim=0)
        comp_preview_path = out_dir / 'component_preview.png'
        save_sample_grid(cp, comp_preview_path, nrow=4)

    summary = {
        "generated_count": int(cfg.num_gen),
        "sampled_components": int(len(sampled_components)),
        "threshold": float(cfg.threshold),
        "min_keep_area": int(cfg.min_keep_area),
        "canvas_cov_mean": float(np.mean(coverages)),
        "canvas_cov_std": float(np.std(coverages)),
    }
    save_json(summary, out_dir / 'sample_summary.json')

    if run is not None:
        logs = summary.copy()
        if sp is not None:
            logs["samples/canvas_preview"] = wandb.Image(str(sp))
        if comp_preview_path is not None:
            logs["samples/component_preview"] = wandb.Image(str(comp_preview_path))
        run.log(logs)
        run.finish()


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--mode', type=str, required=True, choices=['train','sample'])
    p.add_argument('--data_root', type=str, default='')
    p.add_argument('--out_dir', type=str, required=True)
    p.add_argument('--ckpt', type=str, default='')
    p.add_argument('--component_size', type=int, default=96)
    p.add_argument('--canvas_size', type=int, default=256)
    p.add_argument('--epochs', type=int, default=800)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--timesteps', type=int, default=64)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--base_channels', type=int, default=64)
    p.add_argument('--ema_decay', type=float, default=0.999)
    p.add_argument('--save_every', type=int, default=100)
    p.add_argument('--sample_every', type=int, default=25)
    p.add_argument('--num_sample_grid', type=int, default=16)
    p.add_argument('--num_gen', type=int, default=1000)
    p.add_argument('--threshold', type=float, default=0.44)
    p.add_argument('--min_component_area', type=int, default=30)
    p.add_argument('--min_keep_area', type=int, default=20)
    p.add_argument('--blur_before_threshold', type=float, default=0.4)
    p.add_argument('--max_components_per_canvas', type=int, default=6)
    p.add_argument('--compose_prob', type=float, default=0.60)
    p.add_argument('--min_pca_elongation', type=float, default=2.5)
    p.add_argument('--max_fill_ratio', type=float, default=0.35)
    p.add_argument('--max_area', type=int, default=5000)
    p.add_argument('--bridge_prob', type=float, default=0.45)
    p.add_argument('--bridge_iters', type=int, default=1)
    p.add_argument('--curved_prob', type=float, default=0.90)
    p.add_argument('--scene_warp_prob', type=float, default=0.75)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--wandb_project', type=str, default='')
    p.add_argument('--wandb_entity', type=str, default='')
    p.add_argument('--wandb_run_name', type=str, default='')
    p.add_argument('--wandb_mode', type=str, default='disabled', choices=['online','offline','disabled'])
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config(
        mode=args.mode, data_root=args.data_root, out_dir=args.out_dir, ckpt=args.ckpt,
        component_size=args.component_size, canvas_size=args.canvas_size, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, timesteps=args.timesteps, num_workers=args.num_workers, base_channels=args.base_channels,
        ema_decay=args.ema_decay, save_every=args.save_every, sample_every=args.sample_every,
        num_sample_grid=args.num_sample_grid, num_gen=args.num_gen, threshold=args.threshold,
        min_component_area=args.min_component_area, min_keep_area=args.min_keep_area,
        blur_before_threshold=args.blur_before_threshold, max_components_per_canvas=args.max_components_per_canvas,
        compose_prob=args.compose_prob, min_pca_elongation=args.min_pca_elongation, max_fill_ratio=args.max_fill_ratio,
        max_area=args.max_area, bridge_prob=args.bridge_prob, bridge_iters=args.bridge_iters,
        curved_prob=args.curved_prob, scene_warp_prob=args.scene_warp_prob, seed=args.seed,
        deterministic=args.deterministic, wandb_project=args.wandb_project, wandb_entity=args.wandb_entity,
        wandb_run_name=args.wandb_run_name, wandb_mode=args.wandb_mode,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    if cfg.mode == 'train':
        if not cfg.data_root:
            raise ValueError('--data_root is required in train mode')
        train(cfg)
    else:
        sample_only(cfg)


if __name__ == '__main__':
    main()
