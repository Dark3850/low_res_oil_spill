from pathlib import Path
import argparse
import random
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

QC_MASK_ROOT = Path('runs/v12_7c_generated_masks_qc')
REAL_BACKGROUND_ROOT = Path('clean_background')
OUT_ROOT = Path('runs/v12_7c_synthetic_sar_pairs_v2')

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

IMG_SIZE = 256
NUM_SYNTH_PER_BANK = 500
HARD_NEGATIVE_PROB = 0.25

RENDER_MODES = {
    'strong_dark': {
        'prob': 0.28, 'attenuation_range': (0.05, 0.18), 'alpha_range': (0.00, 0.15),
        'edge_sigma_range': (0.8, 1.8), 'inner_sigma_range': (1.0, 2.0),
        'slick_speckle_range': (0.006, 0.020), 'bg_speckle_range': (0.06, 0.14),
        'hetero_strength_range': (0.06, 0.16), 'boundary_boost_range': (0.06, 0.14),
        'atten_field_strength_range': (0.12, 0.25),
    },
    'moderate_dark': {
        'prob': 0.30, 'attenuation_range': (0.12, 0.30), 'alpha_range': (0.05, 0.25),
        'edge_sigma_range': (1.0, 2.4), 'inner_sigma_range': (1.0, 2.5),
        'slick_speckle_range': (0.010, 0.030), 'bg_speckle_range': (0.06, 0.14),
        'hetero_strength_range': (0.05, 0.14), 'boundary_boost_range': (0.04, 0.12),
        'atten_field_strength_range': (0.10, 0.22),
    },
    'faint_subtle': {
        'prob': 0.18, 'attenuation_range': (0.25, 0.50), 'alpha_range': (0.15, 0.40),
        'edge_sigma_range': (1.2, 3.0), 'inner_sigma_range': (0.8, 1.8),
        'slick_speckle_range': (0.020, 0.050), 'bg_speckle_range': (0.06, 0.14),
        'hetero_strength_range': (0.03, 0.10), 'boundary_boost_range': (0.02, 0.08),
        'atten_field_strength_range': (0.06, 0.16),
    },
    'fragmented_textured': {
        'prob': 0.24, 'attenuation_range': (0.10, 0.28), 'alpha_range': (0.10, 0.35),
        'edge_sigma_range': (0.8, 2.0), 'inner_sigma_range': (0.8, 1.6),
        'slick_speckle_range': (0.015, 0.045), 'bg_speckle_range': (0.06, 0.14),
        'hetero_strength_range': (0.08, 0.22), 'boundary_boost_range': (0.03, 0.10),
        'atten_field_strength_range': (0.14, 0.30),
    },
}

def load_grayscale(path):
    return np.array(Image.open(path).convert('L')).astype(np.float32)

def load_mask(path):
    return (np.array(Image.open(path).convert('L')) > 0).astype(np.uint8)

def save_grayscale(arr01, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(arr01, 0.0, 1.0)
    Image.fromarray((arr * 255).round().astype(np.uint8), mode='L').save(path)

def normalize01(arr):
    arr = arr.astype(np.float32)
    mn, mx = arr.min(), arr.max()
    return np.zeros_like(arr) if mx <= mn else (arr - mn) / (mx - mn)

def list_qc_banks(qc_root: Path):
    rows = []
    for p in sorted(qc_root.iterdir()):
        kept = p / 'kept_masks'
        if p.is_dir() and kept.exists() and kept.is_dir():
            rows.append({'bank_name': p.name, 'kept_masks_dir': kept})
    return pd.DataFrame(rows)

def find_real_background_images(root: Path):
    exts = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
    return sorted([p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in exts])

def safe_resize_mask(mask, size=(256, 256)):
    pil = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode='L')
    pil = pil.resize((size[1], size[0]), resample=Image.NEAREST)
    return (np.array(pil) > 0).astype(np.uint8)

def safe_resize_gray(img, size=(256, 256)):
    pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8), mode='L')
    pil = pil.resize((size[1], size[0]), resample=Image.BILINEAR)
    return np.array(pil).astype(np.float32) / 255.0

def random_background_patch_from_image(img01, out_size=256):
    h, w = img01.shape
    if h < out_size or w < out_size:
        return safe_resize_gray(img01, (out_size, out_size))
    y = random.randint(0, h - out_size)
    x = random.randint(0, w - out_size)
    return img01[y:y + out_size, x:x + out_size].copy()

def choose_background_patch(background_paths, out_size=256):
    path = random.choice(background_paths)
    arr = normalize01(load_grayscale(path))
    return random_background_patch_from_image(arr, out_size), path

def gamma_noise(shape, std=0.08):
    std = max(float(std), 1e-6)
    k = 1.0 / (std ** 2)
    theta = 1.0 / k
    return np.random.gamma(shape=k, scale=theta, size=shape).astype(np.float32)

def low_freq_field(shape, sigma=16, strength=0.08):
    field = np.random.randn(*shape).astype(np.float32)
    field = ndi.gaussian_filter(field, sigma=sigma)
    field = field - field.mean()
    s = field.std()
    if s > 1e-8:
        field = field / s
    field = 1.0 + strength * field
    return np.clip(field, 0.5, 1.5)

def choose_mode(mode_dict):
    names = list(mode_dict.keys())
    probs = np.array([mode_dict[n]['prob'] for n in names], dtype=np.float64)
    probs = probs / probs.sum()
    return np.random.choice(names, p=probs)

def make_soft_mask(mask, sigma):
    soft = ndi.gaussian_filter(mask.astype(np.float32), sigma=sigma)
    if soft.max() > 0:
        soft = soft / soft.max()
    return np.clip(soft, 0.0, 1.0)

def perturb_mask(mask):
    m = mask.astype(np.uint8)
    if random.random() < 0.4:
        m = ndi.binary_dilation(m, iterations=random.choice([1, 1, 2])).astype(np.uint8)
    if random.random() < 0.4:
        m = ndi.binary_erosion(m, iterations=random.choice([1, 1, 2])).astype(np.uint8)
    if random.random() < 0.5:
        noise = np.random.randn(*m.shape).astype(np.float32)
        noise = ndi.gaussian_filter(noise, sigma=random.uniform(2.0, 6.0))
        noise = (noise - noise.mean()) / (noise.std() + 1e-8)
        j = (noise > random.uniform(0.0, 0.6)).astype(np.uint8)
        if random.random() < 0.5:
            m = np.clip(m | j, 0, 1)
        else:
            m = np.clip(m & (~j.astype(bool)), 0, 1).astype(np.uint8)
    return m.astype(np.uint8)

def inject_fragmentation(mask):
    field = np.random.randn(*mask.shape).astype(np.float32)
    field = ndi.gaussian_filter(field, sigma=random.uniform(3.0, 8.0))
    field = (field - field.mean()) / (field.std() + 1e-8)
    out = mask.copy().astype(np.uint8)
    out[(field > random.uniform(0.8, 1.4)) & (mask > 0)] = 0
    return out

def random_dark_lookalike_mask(shape):
    h, w = shape
    canvas = np.zeros((h, w), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(random.randint(1, 4)):
        cy = random.uniform(0.15 * h, 0.85 * h)
        cx = random.uniform(0.15 * w, 0.85 * w)
        ry = random.uniform(8, 30)
        rx = random.uniform(18, 55)
        ang = random.uniform(0, np.pi)
        xrot = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
        yrot = -(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)
        blob = ((xrot / rx) ** 2 + (yrot / ry) ** 2) <= 1.0
        canvas = np.clip(canvas | blob.astype(np.uint8), 0, 1)
    return perturb_mask(canvas)

def attenuation_field(shape, base_att, strength):
    field = low_freq_field(shape, sigma=random.uniform(10, 24), strength=strength)
    return np.clip(base_att * field, 0.02, 0.9)

def synthesize_sar_v2(bg01, mask01, render_modes, hard_negative=False):
    bg = np.clip(bg01.astype(np.float32), 0.0, 1.0)
    if hard_negative:
        mode_name = 'hard_negative'
        mask = random_dark_lookalike_mask(bg.shape)
        target_mask = np.zeros_like(mask, dtype=np.uint8)
        params = {
            'attenuation_range': (0.18, 0.45), 'alpha_range': (0.20, 0.55),
            'edge_sigma_range': (1.0, 2.6), 'inner_sigma_range': (0.8, 1.8),
            'slick_speckle_range': (0.03, 0.07), 'bg_speckle_range': (0.06, 0.14),
            'hetero_strength_range': (0.03, 0.10), 'boundary_boost_range': (0.01, 0.05),
            'atten_field_strength_range': (0.06, 0.15),
        }
    else:
        mode_name = choose_mode(render_modes)
        params = render_modes[mode_name]
        mask = perturb_mask((mask01 > 0).astype(np.uint8))
        if mode_name == 'fragmented_textured':
            mask = inject_fragmentation(mask)
        target_mask = (mask > 0).astype(np.uint8)
    if mask.sum() == 0:
        return bg.copy(), {'mode': mode_name, 'empty_after_perturb': 1}, target_mask
    base_att = random.uniform(*params['attenuation_range'])
    alpha = random.uniform(*params['alpha_range'])
    edge_sigma = random.uniform(*params['edge_sigma_range'])
    inner_sigma = random.uniform(*params['inner_sigma_range'])
    slick_speckle_std = random.uniform(*params['slick_speckle_range'])
    bg_speckle_std = random.uniform(*params['bg_speckle_range'])
    hetero_strength = random.uniform(*params['hetero_strength_range'])
    boundary_boost = random.uniform(*params['boundary_boost_range'])
    atten_field_strength = random.uniform(*params['atten_field_strength_range'])
    soft = make_soft_mask(mask, sigma=edge_sigma)
    bg_blur = ndi.gaussian_filter(bg, sigma=inner_sigma)
    att_map = attenuation_field(bg.shape, base_att=base_att, strength=atten_field_strength)
    hetero = low_freq_field(bg.shape, sigma=random.uniform(10, 24), strength=hetero_strength)
    boundary = np.clip(soft - mask.astype(np.float32), 0.0, 1.0)
    slick_mix = alpha * bg + (1.0 - alpha) * bg_blur
    slick_base = np.clip(att_map * slick_mix * hetero * (1.0 - boundary_boost * boundary), 0.0, 1.0)
    bg_speckled = np.clip(bg * gamma_noise(bg.shape, std=bg_speckle_std), 0.0, 1.0)
    slick_speckled = np.clip(slick_base * gamma_noise(bg.shape, std=slick_speckle_std), 0.0, 1.0)
    syn = np.clip((1.0 - soft) * bg_speckled + soft * slick_speckled, 0.0, 1.0)
    meta = {
        'mode': mode_name, 'base_attenuation': base_att, 'alpha': alpha,
        'edge_sigma': edge_sigma, 'inner_sigma': inner_sigma,
        'slick_speckle_std': slick_speckle_std, 'bg_speckle_std': bg_speckle_std,
        'hetero_strength': hetero_strength, 'boundary_boost': boundary_boost,
        'atten_field_strength': atten_field_strength, 'hard_negative': int(hard_negative),
    }
    return syn, meta, target_mask

def generate_all(qc_mask_root=QC_MASK_ROOT, background_root=REAL_BACKGROUND_ROOT,
                 out_root=OUT_ROOT, num_synth_per_bank=NUM_SYNTH_PER_BANK):
    qc_mask_root = Path(qc_mask_root)
    background_root = Path(background_root)
    out_root = Path(out_root)
    banks_df = list_qc_banks(qc_mask_root)
    background_paths = find_real_background_images(background_root)
    all_records = []
    for _, brow in banks_df.iterrows():
        bank_name = brow['bank_name']
        kept_dir = Path(brow['kept_masks_dir'])
        mask_paths = sorted(kept_dir.glob('*.png'))
        out_bank = out_root / bank_name
        (out_bank / 'images').mkdir(parents=True, exist_ok=True)
        (out_bank / 'masks').mkdir(parents=True, exist_ok=True)
        print(f'Generating bank: {bank_name} | masks available: {len(mask_paths)}')
        for i in range(num_synth_per_bank):
            hard_negative = (random.random() < HARD_NEGATIVE_PROB)
            mp = random.choice(mask_paths)
            mask = safe_resize_mask(load_mask(mp), (IMG_SIZE, IMG_SIZE))
            bg, bg_path = choose_background_patch(background_paths, out_size=IMG_SIZE)
            syn, meta, target_mask = synthesize_sar_v2(bg, mask, RENDER_MODES, hard_negative=hard_negative)
            img_name = f'syn_{i:06d}.png'
            save_grayscale(syn, out_bank / 'images' / img_name)
            save_grayscale(target_mask.astype(np.float32), out_bank / 'masks' / img_name)
            all_records.append({'bank_name': bank_name, 'img_name': img_name, 'mask_source': str(mp), 'background_source': str(bg_path), **meta})
    out_root.mkdir(parents=True, exist_ok=True)
    metadata_path = out_root / 'synthetic_generation_metadata_v2.csv'
    pd.DataFrame(all_records).to_csv(metadata_path, index=False)
    print('Saved metadata to', metadata_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Render synthetic SAR images from generated masks.')
    parser.add_argument('--qc_mask_root', default=str(QC_MASK_ROOT))
    parser.add_argument('--background_root', default=str(REAL_BACKGROUND_ROOT))
    parser.add_argument('--out_root', default=str(OUT_ROOT))
    parser.add_argument('--num_synth_per_bank', type=int, default=NUM_SYNTH_PER_BANK)
    args = parser.parse_args()
    generate_all(
        qc_mask_root=args.qc_mask_root,
        background_root=args.background_root,
        out_root=args.out_root,
        num_synth_per_bank=args.num_synth_per_bank,
    )
