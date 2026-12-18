"""Remove tile seams and lighting from stitched microscope images, losslessly."""
import argparse, csv, glob, json, os
import cv2
import numpy as np
from scipy.ndimage import median_filter

EXTS = ('.bmp', '.png', '.tif', '.tiff', '.jpg', '.jpeg')
DARK, SAT = 8, 250


def read_bgr(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise IOError('cannot read ' + path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return im[..., :3]


def to_gray8(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)


def _jumps(logg, axis):
    """Typical brightness jump between neighbouring columns (axis=1) or rows (axis=0)."""
    return np.median(np.abs(np.diff(logg, axis=axis)), axis=1 - axis)


def _boundary_strength(d, T):
    idx = np.arange(len(d))
    b = ((idx + 1) % T) == 0
    return d[b].mean() / (np.median(d) + 1e-6) if b.any() else 0.0


def _tile_width(d, L, lo=60):
    idx = np.arange(len(d))
    divs = [T for T in range(lo, L // 3 + 1) if L % T == 0]
    if not divs:
        return None, 0.0
    sc = {T: _boundary_strength(d, T) for T in divs}
    T = max(divs, key=lambda t: sc[t])
    changed = True
    while changed:
        changed = False
        for t in sorted(divs):
            if t < T and T % t == 0:
                extra = (((idx + 1) % t) == 0) & (((idx + 1) % T) != 0)
                if extra.any() and d[extra].mean() / (np.median(d) + 1e-6) >= 0.7 * sc[T]:
                    T, changed = t, True
                    break
    return T, sc[T]


KNOWN_TILES = [(102, 77), (410, 307)]


def _fold_consistency(gray, valid, Tx, Ty):
    L = np.log(gray.astype(np.float32) + 1)
    small = cv2.resize(L, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    hp = L - cv2.resize(cv2.GaussianBlur(small, (0, 0), 40), (L.shape[1], L.shape[0]))
    H, W = L.shape
    key = (np.arange(H) % Ty)[:, None] * Tx + (np.arange(W) % Tx)[None, :]
    half = ((np.arange(H) // Ty) % 2 == 0)[:, None] & np.ones((1, W), bool)
    maps = []
    for sel in (half, ~half):
        m = valid & sel
        v = np.clip(hp[m], -0.3, 0.3)
        f = np.bincount(key[m], v, Tx * Ty) / np.maximum(np.bincount(key[m], minlength=Tx * Ty), 1)
        f = cv2.GaussianBlur(f.reshape(Ty, Tx).astype(np.float32), (0, 0), 3)
        maps.append(f - f.mean())
    a, b = maps
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def tile_grid(gray, tile=None):
    if tile:
        return tile
    H, W = gray.shape
    valid = (gray > DARK) & (gray < SAT)
    known = [(tx, ty) for tx, ty in KNOWN_TILES if W % tx == 0 and H % ty == 0]
    scored = [(_fold_consistency(gray, valid, tx, ty), (tx, ty)) for tx, ty in known]
    if scored:
        c, t = max(scored)
        if c > 0.5:
            return t
    logg = np.log(gray.astype(np.float32) + 1)
    H, W = gray.shape
    Tx, sx = _tile_width(_jumps(logg, 1), W)
    if Tx is None:
        raise ValueError('image width is not a whole number of tiles; pass --tile WxH')

    dy = _jumps(logg, 0)
    divs = [T for T in range(int(0.55 * Tx), int(0.95 * Tx) + 1) if H % T == 0]
    if not divs:
        raise ValueError('image height is not a whole number of tiles; pass --tile WxH')
    scored = [(_boundary_strength(dy, T), T) for T in divs]
    best_s, best_T = max(scored)
    Ty = best_T if best_s > 1.5 else min(divs, key=lambda t: abs(t - 0.755 * Tx))
    return Tx, Ty


def estimate_flat(bgr, Tx, Ty, valid):
    H, W, _ = bgr.shape
    U = np.arange(W) % Tx
    V = np.arange(H) % Ty
    tid = (np.arange(H) // Ty)[:, None] * (W // Tx) + (np.arange(W) // Tx)[None, :]
    key = (V[:, None] * Tx + U[None, :])
    logI = np.log(bgr.astype(np.float32) + 1.0)
    F = np.zeros((Ty, Tx, 3), np.float32)
    ntile = tid.max() + 1
    for c in range(3):
        L = logI[..., c]
        med = np.full(ntile, np.nan, np.float32)
        flat_t, flat_L = tid[valid], L[valid]
        order = np.argsort(flat_t, kind='stable')
        st, sL = flat_t[order], flat_L[order]
        b = np.searchsorted(st, np.arange(ntile + 1))
        for t in range(ntile):
            if b[t + 1] - b[t] > 0.3 * Tx * Ty:
                med[t] = np.median(sL[b[t]:b[t + 1]])
        mt = med[tid]
        ok = valid & ~np.isnan(mt)
        k = key[ok]
        v = (L - np.nan_to_num(mt))[ok]
        order = np.argsort(k, kind='stable')
        ks, vs = k[order], v[order]
        bb = np.searchsorted(ks, np.arange(Tx * Ty + 1))
        f = np.zeros(Tx * Ty, np.float32)
        for i in range(Tx * Ty):
            if bb[i + 1] > bb[i]:
                f[i] = np.median(vs[bb[i]:bb[i + 1]])
        f = cv2.GaussianBlur(f.reshape(Ty, Tx), (0, 0), max(1.0, Tx / 50.0),
                             borderType=cv2.BORDER_REFLECT)
        F[..., c] = f - f.mean()
    return np.exp(F)


def saturation_mask(bgr, hi=250, near=230):
    m = (bgr.max(axis=2) >= hi).astype(np.uint8)
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return (m.astype(bool)) | (closed.astype(bool) & (bgr.max(axis=2) >= near))


def tile_gains(img, Tx, Ty, clipped=None, strip=2, prior=5.0):
    """One brightness factor per tile from the brightness step across each shared edge."""
    H, W, _ = img.shape
    nx, ny = W // Tx, H // Ty
    m = img.mean(axis=2)
    L = np.log(m + 1.0)
    bad = (m < 15) | (img.max(axis=2) > 230)
    if clipped is not None:
        bad |= cv2.dilate(clipped.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    eqs = []
    tid = lambda i, j: j * nx + i
    for j in range(ny):
        for i in range(nx):
            ys, xs = slice(j * Ty, (j + 1) * Ty), slice(i * Tx, (i + 1) * Tx)
            if i + 1 < nx:
                x = (i + 1) * Tx
                a, b = L[ys, x - strip:x].mean(1), L[ys, x:x + strip].mean(1)
                ok = ~(bad[ys, x - 1] | bad[ys, x])
                d = (b - a)[ok]
                if d.size > 0.5 * Ty:
                    d = d[np.abs(d - np.median(d)) < 3 * 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-6]
                    eqs.append((tid(i, j), tid(i + 1, j), float(np.median(d)), d.size / Ty))
            if j + 1 < ny:
                y = (j + 1) * Ty
                a, b = L[y - strip:y, xs].mean(0), L[y:y + strip, xs].mean(0)
                ok = ~(bad[y - 1, xs] | bad[y, xs])
                d = (b - a)[ok]
                if d.size > 0.5 * Tx:
                    d = d[np.abs(d - np.median(d)) < 3 * 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-6]
                    eqs.append((tid(i, j), tid(i, j + 1), float(np.median(d)), d.size / Tx))
    n = nx * ny
    A = np.zeros((len(eqs), n)); y = np.zeros(len(eqs)); w = np.zeros(len(eqs))
    for k, (ta, tb, d, wt) in enumerate(eqs):
        A[k, tb] = 1.0; A[k, ta] = -1.0; y[k] = d; w[k] = wt
    Aw = A * w[:, None]
    g = np.linalg.solve(A.T @ Aw + prior * np.eye(n), Aw.T @ y)
    g = np.clip(g, -0.05, 0.05)

    if len(eqs):
        before = np.average(np.abs(y), weights=w)
        after = np.average(np.abs(y - A @ g), weights=w)
        if after > 0.9 * before:
            g[:] = 0.0
    return np.exp(-g).reshape(ny, nx)


def measure_angle(gray, Tx, Ty, max_shift=None):
    from scipy.ndimage import gaussian_filter1d
    g = np.log(gray.astype(np.float32) + 1)
    g = g - cv2.GaussianBlur(g, (0, 0), 6)
    H, W = g.shape
    valid = (gray > DARK) & (gray < SAT)
    if max_shift is None:
        max_shift = max(8, int(0.06 * Tx))
    seg = min(4 * Ty, 320)
    yy = np.arange(H, dtype=np.float32)
    shifts = []

    def ncc(a, right, sl, s):
        c = np.interp(yy[sl] - s, yy, right); c = c - c.mean()
        return float(np.dot(a, c) / (np.linalg.norm(a) * np.linalg.norm(c) + 1e-9))

    for b in range(Tx, W - 1, Tx):
        left = gaussian_filter1d(g[:, b - 2:b].mean(1), 0.8)
        right = gaussian_filter1d(g[:, b:b + 2].mean(1), 0.8)
        for y0 in range(max_shift, H - seg - max_shift, seg // 2):
            sl = slice(y0, y0 + seg)
            if valid[sl, b - 1:b + 1].mean() < 0.9:
                continue
            a = left[sl] - left[sl].mean()
            if a.std() < 1e-4:
                continue
            coarse = max(range(-max_shift, max_shift + 1), key=lambda s: ncc(a, right, sl, s))
            fine = np.arange(coarse - 1, coarse + 1.0001, 0.05)
            vals = [ncc(a, right, sl, s) for s in fine]
            i = int(np.argmax(vals))
            if vals[i] > 0.5:
                shifts.append(fine[i])
    if len(shifts) < 5:
        return None, len(shifts)
    med = float(np.median(shifts))

    return float(np.degrees(np.arctan(-med / Tx))), len(shifts)


def _in_tile_shift(T, slope):
    d = np.round(slope * np.arange(T)).astype(int)
    return d - int(np.round(d.mean()))


def measure_angles(gray, Tx, Ty):
    """Column and row tilt measured separately: (col_deg, row_deg, n_col, n_row)."""
    a_col, n_col = measure_angle(gray, Tx, Ty)
    a_row, n_row = measure_angle(np.ascontiguousarray(gray.T), Ty, Tx)
    if a_row is not None:
        a_row = -a_row
    if a_col is None:
        a_col = a_row
    if a_row is None:
        a_row = a_col
    return a_col, a_row, n_col, n_row


def shear_align(img, Tx, Ty, angle_deg, pad=None):
    """Whole-pixel moves only."""
    a_col, a_row = angle_deg if isinstance(angle_deg, (tuple, list)) else (angle_deg, angle_deg)
    dy_t = _in_tile_shift(Tx, np.tan(np.radians(a_col)))
    dx_t = _in_tile_shift(Ty, -np.tan(np.radians(a_row)))
    if pad is None:
        pad = int(max(np.abs(dy_t).max(initial=0), np.abs(dx_t).max(initial=0))) + 1
    H, W = img.shape[:2]
    out = np.zeros((H + 2 * pad, W + 2 * pad) + img.shape[2:], img.dtype)
    filled = np.zeros(out.shape[:2], bool)
    out[pad:pad + H, pad:pad + W] = img
    filled[pad:pad + H, pad:pad + W] = True
    dy = dy_t[np.arange(W) % Tx]
    dx = dx_t[np.arange(H) % Ty]
    for x in range(W):
        if dy[x]:
            out[:, pad + x] = np.roll(out[:, pad + x], dy[x], axis=0)
            filled[:, pad + x] = np.roll(filled[:, pad + x], dy[x], axis=0)
    for y in range(H):
        if dx[y]:
            out[pad + y] = np.roll(out[pad + y], dx[y], axis=0)
            filled[pad + y] = np.roll(filled[pad + y], dx[y], axis=0)
    return out, filled, {'angle_deg': angle_deg, 'pad': pad,
                         'dy_per_column': dy.tolist(), 'dx_per_row': dx.tolist()}


def seam_score(img, Tx, Ty):
    g = np.log(to_gray8(img).astype(np.float32) + 1)
    res = {}
    for ax, T, n in ((1, Tx, 'x'), (0, Ty, 'y')):
        d = np.median(np.abs(np.diff(g, axis=ax)), axis=1 - ax)
        idx = np.arange(len(d)); b = ((idx + 1) % T) == 0
        res[n] = float(d[b].mean() / d[~b].mean())
    return res


def tile_pattern(img, Tx, Ty, mask):
    L = np.log(to_gray8(img).astype(np.float32) + 1)
    small = cv2.resize(L, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    sig = max(40.0, 0.4 * max(Tx, Ty))
    hp = L - cv2.resize(cv2.GaussianBlur(small, (0, 0), sig), (L.shape[1], L.shape[0]))
    H, W = L.shape
    key = (np.arange(H) % Ty)[:, None] * Tx + (np.arange(W) % Tx)[None, :]
    v = np.clip(hp[mask], -0.3, 0.3)
    f = np.bincount(key[mask], v, Tx * Ty) / np.maximum(np.bincount(key[mask], minlength=Tx * Ty), 1)
    f = cv2.GaussianBlur(f.reshape(Ty, Tx).astype(np.float32), (0, 0), 2)
    return float(f.std() * 100)


def count_specks(img, valid):
    g = to_gray8(img / max(img[valid].max(), 1) * 255).astype(np.float32)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    mask = (((bg - g) / (bg + 1) > 0.25) & valid).astype(np.uint8)
    return cv2.connectedComponents(mask, connectivity=8)[0] - 1


def material_labels(img, valid, k=3):
    """Group pixels by colour (Lab a*, b*), so each material can get its own lighting map."""
    sm = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), 6)
    ab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)[..., 1:]
    X = ab[valid]
    idx = np.random.default_rng(0).choice(len(X), min(200000, len(X)), replace=False)
    cv2.setRNGSeed(0)
    _, _, C = cv2.kmeans(X[idx], k, None, (3, 50, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    d = ((ab[..., None, :] - C[None, None]) ** 2).sum(-1)
    return cv2.medianBlur(d.argmin(-1).astype(np.uint8), 15)


def _masked_flat(img, Tx, Ty, mask, sig):
    H, W, _ = img.shape
    key = (np.arange(H) % Ty)[:, None] * Tx + (np.arange(W) % Tx)[None, :]
    m = mask.astype(np.float32)
    den = cv2.GaussianBlur(m, (0, 0), sig)
    ok = mask & (den > 0.2)
    k = key[ok]
    n = np.bincount(k, minlength=Tx * Ty)
    F = np.zeros((Ty, Tx, 3), np.float32)
    for c in range(3):
        L = np.log(img[..., c].astype(np.float32) + 1)
        loc = cv2.GaussianBlur(L * m, (0, 0), sig) / np.maximum(den, 1e-6)
        v = np.clip((L - loc)[ok], -0.2, 0.2)
        F[..., c] = (np.bincount(k, v, Tx * Ty) / np.maximum(n, 1)).reshape(Ty, Tx)
    return F, n.reshape(Ty, Tx)


def material_flats(img, ok, labels, Tx, Ty, k=3):
    """Extra lighting map per material, kept only where it weakens that material's tile pattern."""
    H, W, _ = img.shape
    VV, UU = np.meshgrid(np.arange(H) % Ty, np.arange(W) % Tx, indexing='ij')
    Fs = np.zeros((k, Ty, Tx, 3), np.float32)
    for i in range(k):
        m = ok & (labels == i)
        if m.mean() < 0.03:
            continue
        Fi, n = _masked_flat(img, Tx, Ty, m, 1.5 * Tx)
        Fi = cv2.GaussianBlur(Fi, (0, 0), 2) * (n / (n + 20.0))[..., None]
        Fi -= Fi.mean((0, 1))
        before = tile_pattern(img, Tx, Ty, m)
        after = tile_pattern(img / np.exp(Fi)[VV, UU], Tx, Ty, m)
        if after < 0.85 * before:
            Fs[i] = Fi
    return Fs


def _edge_profile(L, ok, b, T_along, axis):
    if axis == 1:
        a = L[:, b-3:b].mean(1); c = L[:, b:b+3].mean(1); v = ok[:, b-3:b].all(1) & ok[:, b:b+3].all(1)
    else:
        a = L[b-3:b].mean(0); c = L[b:b+3].mean(0); v = ok[b-3:b].all(0) & ok[b:b+3].all(0)
    d = c - a
    out = np.zeros_like(d)
    n = len(d)
    for s in range(0, n, T_along):
        seg = slice(s, min(s+T_along, n)); dd = d[seg]; vv = v[seg]
        if vv.sum() < 0.3 * len(dd):
            continue
        idx = np.arange(len(dd))
        med = np.median(dd[vv])
        vv = vv & (np.abs(dd - med) < 0.15)
        if vv.sum() < 0.3 * len(dd):
            continue
        f = np.interp(idx, idx[vv], dd[vv])
        f = median_filter(f, size=max(25, T_along // 3), mode='nearest')
        f = cv2.GaussianBlur(f.reshape(-1,1).astype(np.float32), (0,0), 4, borderType=cv2.BORDER_REPLICATE).ravel()
        out[seg] = np.clip(f, -0.3, 0.3)
    return out

def edge_profiles(img, ok, Tx, Ty):
    H, W, _ = img.shape
    L = np.log(img.astype(np.float32) + 1)
    dv = np.zeros((len(range(Tx, W, Tx)), H, 3), np.float32)
    dh = np.zeros((len(range(Ty, H, Ty)), W, 3), np.float32)
    for c in range(3):
        for i, b in enumerate(range(Tx, W, Tx)):
            dv[i, :, c] = _edge_profile(L[..., c], ok, b, Ty, 1)
        for i, b in enumerate(range(Ty, H, Ty)):
            dh[i, :, c] = _edge_profile(L[..., c], ok, b, Tx, 0)
    return dv, dh

def level_field(dv, dh, H, W, Tx, Ty):
    C = np.zeros((H, W, 3), np.float32)
    u = np.arange(Tx); hw = Tx / 2.0
    wl = np.clip(1 - (u + 0.5) / hw, 0, 1)
    wr = wl[::-1]
    for i, b in enumerate(range(Tx, W, Tx)):
        C[:, b-Tx:b] += 0.5 * dv[i][:, None, :] * wr[None, :, None]
        e = min(b+Tx, W)
        C[:, b:e] -= 0.5 * dv[i][:, None, :] * wl[None, :e-b, None]
    v = np.arange(Ty); hh = Ty / 2.0
    wt = np.clip(1 - (v + 0.5) / hh, 0, 1); wb = wt[::-1]
    for i, b in enumerate(range(Ty, H, Ty)):
        C[b-Ty:b] += 0.5 * dh[i][None, :, :] * wb[:, None, None]
        e = min(b+Ty, H)
        C[b:e] -= 0.5 * dh[i][None, :, :] * wt[:e-b, None, None]
    return C

def _clean_mask(img, ok):
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, k)
    fg = cv2.morphologyEx(g, cv2.MORPH_OPEN, k)
    spot = ((bg - g) / (bg + 1) > 0.15) | ((g - fg) / (g + 1) > 0.15)
    spot = cv2.dilate(spot.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return ok & ~spot


def level_seams(img, ok, Tx, Ty, iters=3):
    """Match brightness across every tile edge, segment by segment, tapering to the tile centre."""
    H, W, _ = img.shape
    ok = _clean_mask(img, ok)
    profs = []; Ct = np.zeros((H, W, 3), np.float32); cur = img
    for _ in range(iters):
        dv, dh = edge_profiles(cur, ok, Tx, Ty)
        profs.append((dv, dh))
        Ct += level_field(dv, dh, H, W, Tx, Ty)
        cur = img * np.exp(Ct)
    return cur, Ct, profs


def process(path, out_dir, flat=None, angle=None, tile=None, align=True, angle_source='given',
            use_tile_gains=False, use_level=True, use_materials=True):
    name = os.path.splitext(os.path.basename(path))[0]
    bgr = read_bgr(path)
    H, W, _ = bgr.shape
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    valid = (gray > DARK) & (gray < SAT)

    Tx, Ty = tile_grid(gray, tile)
    if flat is not None and flat.shape[:2] != (Ty, Tx):
        print(f'  ! calibration flat is {flat.shape[1]}x{flat.shape[0]}, tiles here are {Tx}x{Ty}: '
              'learning the flat from this image instead')
        flat = None
    F = flat if flat is not None else estimate_flat(bgr, Tx, Ty, valid)
    VV, UU = np.meshgrid(np.arange(H) % Ty, np.arange(W) % Tx, indexing='ij')

    clipped = saturation_mask(bgr)
    corr = bgr.astype(np.float32) / F[VV, UU]

    G = tile_gains(corr, Tx, Ty, clipped) if use_tile_gains else np.ones((H // Ty, W // Tx))
    tg = np.repeat(np.repeat(G, Ty, 0), Tx, 1)[:H, :W]
    corr *= tg[..., None]
    ok = valid & ~cv2.dilate(clipped.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    labels, Fs = None, None
    Mt = np.zeros_like(corr)
    if use_materials:
        labels = material_labels(corr, valid & ~clipped)
        Fs = material_flats(corr, _clean_mask(corr, ok), labels, Tx, Ty)
        if np.any(Fs):
            Mt = Fs[labels, VV, UU]
            corr /= np.exp(Mt)
        else:
            labels, Fs = None, None
    Ct = np.zeros_like(corr)
    profs = []
    if use_level:
        corr, Ct, profs = level_seams(corr, ok, Tx, Ty)
    corr[clipped] = bgr[clipped]

    scale16 = float(min(1.0, 65535.0 / (corr.max() * 256 + 1e-6)))
    m16 = np.clip(np.round(corr * 256 * scale16), 0, 65535).astype(np.uint16)
    k8 = float(np.median(gray[valid]) / max(np.median(to_gray8(corr)[valid]), 1))
    v8 = np.clip(corr * k8, 0, 255).astype(np.uint8)

    os.makedirs(os.path.join(out_dir, 'correction_maps'), exist_ok=True)
    info = {'image': name, 'width': W, 'height': H, 'tile_w': Tx, 'tile_h': Ty,
            'tile_gains': bool(use_tile_gains), 'seam_levelling': bool(profs),
            'material_maps': 0 if Fs is None else int(np.any(Fs, axis=(1, 2, 3)).sum()),
            'clipped_pct': round(float(clipped.mean() * 100), 2),
            'input_lossy_jpeg': path.lower().endswith(('.jpg', '.jpeg')),
            'tiles': (W // Tx) * (H // Ty), 'flat_source': 'calibration' if flat is not None else 'self',
            'scale16': scale16}

    os.makedirs(out_dir, exist_ok=True)
    maps = os.path.join(out_dir, 'correction_maps'); os.makedirs(maps, exist_ok=True)
    np.save(os.path.join(maps, f'{name}_flatfield.npy'), F)
    np.save(os.path.join(maps, f'{name}_tilegain.npy'), G)
    if Fs is not None:
        np.save(os.path.join(maps, f'{name}_material_flats.npy'), Fs)
        cv2.imwrite(os.path.join(maps, f'{name}_materials.png'), labels)
    if profs:
        np.savez_compressed(os.path.join(maps, f'{name}_seamlevel.npz'),
                            **{f'{k}{i}': p[j] for i, p in enumerate(profs) for j, k in enumerate('vh')})
    cv2.imwrite(os.path.join(maps, f'{name}_clipped_mask.png'), clipped.astype(np.uint8) * 255)

    rebuilt = (m16.astype(np.float32) / 256 / scale16) / np.exp(Ct) * np.exp(Mt) / tg[..., None] * F[VV, UU]
    rebuilt[clipped] = m16[clipped].astype(np.float32) / 256 / scale16
    err = np.abs(np.round(rebuilt) - bgr)[valid]
    change = np.log(corr.mean(2) + 1) - np.log(bgr.astype(np.float32).mean(2) + 1)
    inner = valid & (UU > 1) & (UU < Tx - 2) & (VV > 1) & (VV < Ty - 2)
    lap_c = np.median(np.abs(cv2.Laplacian(change, cv2.CV_32F))[inner])
    lap_i = np.median(np.abs(cv2.Laplacian(np.log(bgr.astype(np.float32).mean(2) + 1), cv2.CV_32F))[inner])
    s0, s1 = seam_score(bgr.astype(np.float32), Tx, Ty), seam_score(corr * k8, Tx, Ty)
    pm = valid & ~clipped
    info.update({'rebuild_exact_pct': round(float(np.mean(err == 0) * 100), 3),
                 'rebuild_max_err': int(err.max()) if err.size else 0,
                 'change_detail_pct': round(float(lap_c / lap_i * 100), 2),
                 'tile_pattern_before_pct': round(tile_pattern(bgr.astype(np.float32), Tx, Ty, pm), 2),
                 'tile_pattern_after_pct': round(tile_pattern(corr * k8, Tx, Ty, pm), 2),
                 'seam_x_before': round(s0['x'], 2), 'seam_x_after': round(s1['x'], 2),
                 'seam_y_before': round(s0['y'], 2), 'seam_y_after': round(s1['y'], 2),
                 'specks_original': count_specks(bgr.astype(np.float32), valid),
                 'specks_corrected': count_specks(corr, valid)})

    if align:
        if angle is None:
            ac, ar, nc, nr = measure_angles(to_gray8(corr * k8), Tx, Ty)
            a = None if ac is None else (ac, ar)
            info['angle_measured_from'] = nc + nr
            info['angle_source'] = 'measured'
            if a is None:
                print('  ! not enough structure to measure the camera angle here')
        else:
            a = angle if isinstance(angle, (tuple, list)) else (angle, angle)
            info['angle_source'] = angle_source
        if a is not None:
            a16, filled, shifts = shear_align(m16, Tx, Ty, a)
            a8, _, _ = shear_align(v8, Tx, Ty, a, pad=shifts['pad'])
            kept = int(filled.sum())
            same = bool(np.array_equal(np.sort(m16.reshape(-1, 3), axis=0),
                                       np.sort(a16[filled].reshape(-1, 3), axis=0)))
            vmask, _, _ = shear_align(valid.astype(np.uint8), Tx, Ty, a, pad=shifts['pad'])
            info.update({'angle_deg': round(a[0], 3), 'angle_row_deg': round(a[1], 3), 'pad_px': shifts['pad'],
                         'pixels_kept': kept, 'pixels_total': H * W, 'pixel_values_identical': same,
                         'specks_aligned': count_specks(a16.astype(np.float32) / 256 / scale16,
                                                         vmask.astype(bool))})
            with open(os.path.join(maps, f'{name}_shifts.json'), 'w') as f:
                json.dump(shifts, f)
            cv2.imwrite(os.path.join(out_dir, f'{name}_final_16bit.png'), a16)
            cv2.imwrite(os.path.join(out_dir, f'{name}_final_8bit.png'), a8)
    if not align or info.get('angle_deg') is None:
        cv2.imwrite(os.path.join(out_dir, f'{name}_final_16bit.png'), m16)
        cv2.imwrite(os.path.join(out_dir, f'{name}_final_8bit.png'), v8)

    with open(os.path.join(maps, f'{name}_meta.json'), 'w') as f:
        json.dump(info, f, indent=1)
    return info


def collect(inputs):
    files = []
    for p in inputs:
        if os.path.isdir(p):
            files += sorted(f for f in glob.glob(os.path.join(p, '*')) if f.lower().endswith(EXTS))
        else:
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser(description='Remove tile seams from stitched microscope images losslessly.')
    ap.add_argument('inputs', nargs='+', help='image files or folders')
    ap.add_argument('-o', '--out', default='seamfix_out', help='output folder')
    ap.add_argument('--flat', help='stitched scan of a blank, uniform area (e.g. bare glass) used to '
                                   'learn the lighting pattern once, or a saved *_flatfield.npy')
    ap.add_argument('--angle', type=float, help='camera rotation in degrees (default: measured per image)')
    ap.add_argument('--tile', help='tile size WxH, e.g. 102x77 (default: detected)')
    ap.add_argument('--no-align', action='store_true', help='skip the rotation step')
    ap.add_argument('--no-materials', action='store_true', help='one lighting map for all materials')
    ap.add_argument('--no-level', action='store_true', help='skip matching brightness across tile edges')
    ap.add_argument('--tile-gains', action='store_true',
                    help='also match brightness tile by tile (use when exposure changes between tiles)')
    a = ap.parse_args()

    tile = tuple(int(v) for v in a.tile.lower().split('x')) if a.tile else None
    flat = None
    if a.flat:
        if a.flat.endswith('.npy'):
            flat = np.load(a.flat)
        else:
            fb = read_bgr(a.flat); fg = cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY)
            fT = tile_grid(fg, tile)
            flat = estimate_flat(fb, fT[0], fT[1], (fg > DARK) & (fg < SAT))
            os.makedirs(a.out, exist_ok=True)
            np.save(os.path.join(a.out, 'calibration_flatfield.npy'), flat)
            print(f'calibration flat learned from {a.flat} (tile {fT[0]}x{fT[1]})')

    rows = []
    retry = []
    for f in collect(a.inputs):
        print('processing', f)
        try:
            info = process(f, a.out, flat=flat, angle=a.angle, tile=tile, align=not a.no_align,
                           use_tile_gains=a.tile_gains, use_level=not a.no_level, use_materials=not a.no_materials)
            rows.append(info)
            if not a.no_align and a.angle is None and info.get('angle_deg') is None:
                retry.append((f, len(rows) - 1))
            print(f"  tile {info['tile_w']}x{info['tile_h']}, angle {info.get('angle_deg', '-')}/{info.get('angle_row_deg', '-')} deg, "
                  f"tile pattern {info['tile_pattern_before_pct']}% -> {info['tile_pattern_after_pct']}%, "
                  f"specks {info['specks_original']} -> {info.get('specks_aligned', info['specks_corrected'])}, "
                  f"pixels kept {info.get('pixels_kept', '-')}/{info.get('pixels_total', '-')}")
        except Exception as e:
            print('  ! failed:', e)
            rows.append({'image': os.path.basename(f), 'error': str(e)})

    measured = [(r['angle_deg'], r['angle_row_deg']) for r in rows
                if r.get('angle_source') == 'measured' and 'angle_deg' in r]
    if retry and measured:
        fb = tuple(float(v) for v in np.median(np.array(measured), axis=0))
        for f, i in retry:
            print(f're-processing {f} with the batch median angles {fb[0]:.3f}/{fb[1]:.3f} deg')
            rows[i] = process(f, a.out, flat=flat, angle=fb, tile=tile, align=True,
                              angle_source='batch median', use_tile_gains=a.tile_gains, use_level=not a.no_level, use_materials=not a.no_materials)
    elif retry:
        print('no angle could be measured in this batch; pass --angle to align these images')
    if rows:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(a.out, 'report.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
        print('report written to', os.path.join(a.out, 'report.csv'))


if __name__ == '__main__':
    main()
