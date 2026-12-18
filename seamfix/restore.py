"""Rebuild the original image from seamfix output."""
import argparse, json, os
import cv2
import numpy as np
from seamfix import level_field


def restore(out_dir, name):
    maps = os.path.join(out_dir, 'correction_maps')
    meta = json.load(open(os.path.join(maps, f'{name}_meta.json')))
    img = cv2.imread(os.path.join(out_dir, f'{name}_final_16bit.png'), cv2.IMREAD_UNCHANGED)
    Tx, Ty, H, W = meta['tile_w'], meta['tile_h'], meta['height'], meta['width']
    shifts_path = os.path.join(maps, f'{name}_shifts.json')
    if meta.get('angle_deg') is not None and os.path.exists(shifts_path):
        sh = json.load(open(shifts_path))
        pad, dy, dx = sh['pad'], sh['dy_per_column'], sh['dx_per_row']
        img = img.copy()
        for y in range(H):
            if dx[y]:
                img[pad + y] = np.roll(img[pad + y], -dx[y], axis=0)
        for x in range(W):
            if dy[x]:
                img[:, pad + x] = np.roll(img[:, pad + x], -dy[x], axis=0)
        img = img[pad:pad + H, pad:pad + W]
    F = np.load(os.path.join(maps, f'{name}_flatfield.npy'))
    G = np.load(os.path.join(maps, f'{name}_tilegain.npy'))
    VV, UU = np.meshgrid(np.arange(H) % Ty, np.arange(W) % Tx, indexing='ij')
    tg = np.repeat(np.repeat(G, Ty, 0), Tx, 1)[:H, :W]
    Ct = np.zeros((H, W, 3), np.float32)
    lpath = os.path.join(maps, f'{name}_seamlevel.npz')
    if os.path.exists(lpath):
        z = np.load(lpath)
        i = 0
        while f'v{i}' in z:
            Ct += level_field(z[f'v{i}'], z[f'h{i}'], H, W, Tx, Ty)
            i += 1
    Mt = np.zeros((H, W, 3), np.float32)
    fpath = os.path.join(maps, f'{name}_material_flats.npy')
    if os.path.exists(fpath):
        labels = cv2.imread(os.path.join(maps, f'{name}_materials.png'), cv2.IMREAD_GRAYSCALE)
        Mt = np.load(fpath)[labels, VV, UU]
    orig = img.astype(np.float32) / 256 / meta['scale16'] / np.exp(Ct) * np.exp(Mt) / tg[..., None] * F[VV, UU]
    mpath = os.path.join(maps, f'{name}_clipped_mask.png')
    if os.path.exists(mpath):
        clipped = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE) > 0
        orig[clipped] = img[clipped].astype(np.float32) / 256 / meta['scale16']
    return np.clip(np.round(orig), 0, 255).astype(np.uint8)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out_dir'); ap.add_argument('name')
    ap.add_argument('-o', '--output')
    ap.add_argument('--compare', help='original image, to check the rebuild is exact')
    a = ap.parse_args()
    r = restore(a.out_dir, a.name)
    cv2.imwrite(a.output or f'{a.name}_restored.png', r)
    if a.compare:
        o = cv2.imread(a.compare, cv2.IMREAD_UNCHANGED)[..., :3]
        diff = (r != o).any(axis=2)
        print(f'rebuilt image identical to the original: {not diff.any()} '
              f'({int(diff.sum())} of {diff.size} pixels differ)')
