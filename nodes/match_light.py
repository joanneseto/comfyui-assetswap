"""AssetSwap Match Light: make an inserted image (3D render, packshot, cutout) sit in a scene.

No model, no network, runs instantly. The insert's SHAPE and DESIGN are never changed; only:
  1. tint         the scene's colour cast is applied to the insert (it was lit neutrally, the scene isn't)
  2. levels       the insert's black and white points move toward the scene's (haze, lifted blacks, contrast)
  3. light wrap   a little of the surrounding background bleeds onto the insert's edges (classic VFX comp trick)
"""
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- colour helpers (sRGB <-> Lab, D65)
def _srgb_to_lin(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]])
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])


def _f(t):
    return torch.where(t > 0.008856, t.clamp(min=1e-8) ** (1 / 3), 7.787 * t + 16 / 116)


def _finv(t):
    return torch.where(t > 0.206893, t ** 3, (t - 16 / 116) / 7.787)


def rgb_to_lab(rgb):                       # [..., 3] sRGB 0-1 -> L 0-100, a, b
    xyz = _srgb_to_lin(rgb) @ _M.to(rgb).T / _WHITE.to(rgb)
    fx, fy, fz = _f(xyz).unbind(-1)
    return torch.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], -1)


def lab_to_rgb(lab):
    L, a, b = lab.unbind(-1)
    fy = (L + 16) / 116
    xyz = torch.stack([_finv(fy + a / 500), _finv(fy), _finv(fy - b / 200)], -1) * _WHITE.to(lab)
    return _lin_to_srgb(xyz @ torch.linalg.inv(_M).to(lab).T)


# ---------------------------------------------------------------- mask helpers
def _dilate(m, r):                         # m [H,W] -> grown by r px (separable: fast at large r)
    if r <= 0:
        return m
    x = F.max_pool2d(m[None, None], (2 * r + 1, 1), 1, (r, 0))
    return F.max_pool2d(x, (1, 2 * r + 1), 1, (0, r))[0, 0]


def _erode(m, r):
    return 1 - _dilate(1 - m, r)


def _blur(x, r):                           # x [C,H,W], separable box blur x3 ~ gaussian
    if r <= 0:
        return x
    k = 2 * r + 1
    x = x[None]
    for _ in range(3):                     # separable box blur, 3 passes
        x = F.avg_pool2d(F.pad(x, (0, 0, r, r), mode="replicate"), (k, 1), 1)
        x = F.avg_pool2d(F.pad(x, (r, r, 0, 0), mode="replicate"), (1, k), 1)
    return x[0]


def _pct(v, q):
    if v.numel() == 0:
        return None
    v = v.flatten()
    if v.numel() > 200_000:
        v = v[torch.randint(0, v.numel(), (200_000,), device=v.device)]
    return torch.quantile(v.float(), q)


# ---------------------------------------------------------------- core
def match_light(scene, insert, mask, tint=0.35, levels=0.5, light_wrap=0.3, ring=48, wrap_width=12):
    """scene, insert: [H,W,3] 0-1, same size, insert already placed. mask: [H,W] 1 = insert.
    Returns the matched insert [H,W,3] (only inside the mask is meaningful)."""
    m = (mask > 0.5).float()
    if m.sum() < 16:
        return insert
    lab_s, lab_i = rgb_to_lab(scene), rgb_to_lab(insert)
    near = (_dilate(m, ring) - _dilate(m, 3)).bool()          # scene pixels just around the insert
    inside = m.bool()
    out = lab_i.clone()

    # 1. tint: the scene's average colour cast near the insert (a, b away from neutral)
    if near.any() and tint > 0:
        cast = lab_s[near][:, 1:].mean(0)
        ref_L = lab_s[near][:, 0].mean().clamp(min=1.0)
        weight = (lab_i[..., 0] / ref_L).clamp(0, 1)[..., None]   # dark surfaces pick up less colour
        out[..., 1:] = out[..., 1:] + tint * weight * cast

    # 2. levels: move the insert's black / white points toward the scene's
    if levels > 0:
        Li, Ls = lab_i[..., 0][inside], lab_s[..., 0][~inside]
        bi, wi = _pct(Li, 0.01), _pct(Li, 0.99)
        bs, ws = _pct(Ls, 0.01), _pct(Ls, 0.99)
        if bi is not None and bs is not None and (wi - bi) > 1:
            nb = bi + levels * (bs - bi)
            nw = wi + levels * (torch.minimum(ws, torch.tensor(100.0, device=ws.device)) - wi)
            nw = torch.maximum(nw, nb + 5)
            out[..., 0] = (out[..., 0] - bi) / (wi - bi) * (nw - nb) + nb

    rgb = lab_to_rgb(out)

    # 3. light wrap: blurred surroundings (insert removed) screened onto the insert's inner edge
    if light_wrap > 0 and wrap_width > 0:
        bg = scene.permute(2, 0, 1) * (1 - m)
        w = _blur((1 - m)[None], wrap_width)
        bg = _blur(bg, wrap_width) / w.clamp(min=1e-4)
        band = (m - _erode(m, wrap_width)).clamp(0, 1)
        band = _blur(band[None], max(1, wrap_width // 2))[0] * m
        a = (light_wrap * band)[..., None]
        rgb = 1 - (1 - rgb) * (1 - a * bg.permute(1, 2, 0).clamp(0, 1))

    return torch.where(inside[..., None], rgb.clamp(0, 1), insert)


# ---------------------------------------------------------------- ComfyUI node
class AssetSwapMatchLight:
    DESCRIPTION = ("Make an inserted image sit in the scene: applies the scene's colour cast, moves black/white points "
                   "toward the scene's, and adds light wrap on the edges. Never changes the insert's shape or design.")
    CATEGORY = "AssetSwap"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("matched_insert", "comp")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "scene": ("IMAGE", {"tooltip": "The image the insert goes into."}),
            "insert": ("IMAGE", {"tooltip": "The insert, same size as the scene, already in position."}),
            "insert_mask": ("MASK", {"tooltip": "White = insert. Use the insert's own alpha (before occlusion)."}),
            "tint": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.5, "step": 0.05,
                               "tooltip": "How much of the scene's colour cast goes onto the insert."}),
            "levels": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                 "tooltip": "Move the insert's blacks/whites toward the scene's (haze, contrast)."}),
            "light_wrap": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05,
                                     "tooltip": "Background light bleeding onto the insert's edges."}),
            "ring": ("INT", {"default": 48, "min": 4, "max": 512, "step": 4,
                             "tooltip": "Pixels around the insert sampled for the colour cast."}),
            "wrap_width": ("INT", {"default": 12, "min": 1, "max": 128, "step": 1,
                                   "tooltip": "How far the light wrap reaches into the insert."}),
        }}

    def run(self, scene, insert, insert_mask, tint, levels, light_wrap, ring, wrap_width):
        if insert.shape[1:3] != scene.shape[1:3]:
            insert = F.interpolate(insert.movedim(-1, 1), size=scene.shape[1:3], mode="bilinear",
                                   align_corners=False).movedim(1, -1)
        mask = insert_mask
        if mask.dim() == 2:
            mask = mask[None]
        if mask.shape[1:3] != scene.shape[1:3]:
            mask = F.interpolate(mask[:, None], size=scene.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
        outs, comps = [], []
        for i in range(scene.shape[0]):
            s = scene[i, ..., :3].float()
            ins = insert[min(i, insert.shape[0] - 1), ..., :3].float()
            m = mask[min(i, mask.shape[0] - 1)].float().to(s.device)
            o = match_light(s, ins.to(s.device), m, tint, levels, light_wrap, ring, wrap_width)
            outs.append(o)
            comps.append(s * (1 - m[..., None]) + o * m[..., None])
        return (torch.stack(outs), torch.stack(comps))


NODE_CLASS_MAPPINGS = {"AssetSwapMatchLight": AssetSwapMatchLight}
NODE_DISPLAY_NAME_MAPPINGS = {"AssetSwapMatchLight": "AssetSwap Match Light"}
