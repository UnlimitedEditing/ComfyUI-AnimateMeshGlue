"""Preview of an animated mesh without pytorch3d / Blender / gsplat: points sampled once on the
surface follow their triangles and are drawn with a z-buffer in plain torch."""

import math

import numpy as np
import torch


def surface_colors(mesh, faces_idx, bary):
    """(N, 3) base colours in 0..1 of surface samples, or None if the mesh has no colour."""
    visual = mesh.visual
    try:
        if visual.kind == "texture" and visual.uv is not None:
            material = visual.material
            image = getattr(material, "baseColorTexture", None)
            if image is None:
                image = getattr(material, "image", None)
            if image is not None:
                tex = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
                uv = (visual.uv[mesh.faces[faces_idx]] * bary[..., None]).sum(1) % 1.0
                h, w = tex.shape[:2]
                x = np.clip((uv[:, 0] * w).astype(int), 0, w - 1)
                y = np.clip(((1.0 - uv[:, 1]) * h).astype(int), 0, h - 1)
                return tex[y, x]
        if visual.kind == "vertex":
            vc = np.asarray(visual.vertex_colors, dtype=np.float32)[:, :3] / 255.0
            return (vc[mesh.faces[faces_idx]] * bary[..., None]).sum(1)
    except Exception as e:  # colour is cosmetic: never lose the animation over it
        print(f"[AnimateMesh] preview colour unavailable ({e}); using grey", flush=True)
    return None


@torch.no_grad()
def render_views(mesh, vertices, size, azimuths, device, num_points=400_000, seed=0):
    """(T, len(azimuths), size, size, 3) uint8. Azimuth 0 looks at the mesh from +Z (Y up),
    90 from +X. One fixed camera per view frames the whole animation."""
    rng = np.random.default_rng(seed)
    areas = np.maximum(np.asarray(mesh.area_faces, dtype=np.float64), 0)
    faces_idx = rng.choice(len(mesh.faces), num_points, p=areas / areas.sum())
    r = rng.random((num_points, 2))
    s = np.sqrt(r[:, 0])
    bary = np.stack([1 - s, s * (1 - r[:, 1]), s * r[:, 1]], 1).astype(np.float32)
    colors = surface_colors(mesh, faces_idx, bary)
    if colors is None:
        colors = np.full((num_points, 3), 0.72, dtype=np.float32)
    tri = torch.as_tensor(np.asarray(mesh.faces)[faces_idx], device=device).long()
    bary_t = torch.as_tensor(bary, device=device)[..., None]
    colors_t = torch.as_tensor(np.ascontiguousarray(colors), device=device, dtype=torch.float32)

    lo, hi = vertices.min((0, 1)), vertices.max((0, 1))
    center = torch.as_tensor((lo + hi) / 2, device=device, dtype=torch.float32)
    # radius of the animation around the vertical axis, so that every azimuth fits
    half = float(max(np.hypot(hi[0] - lo[0], hi[2] - lo[2]), hi[1] - lo[1])) / 2 * 1.08
    out = np.empty((len(vertices), len(azimuths), size, size, 3), dtype=np.uint8)
    offs = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for t, verts in enumerate(vertices):
        v = torch.as_tensor(verts, device=device, dtype=torch.float32) - center
        corners = v[tri]
        pts = (corners * bary_t).sum(1)
        n = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        n = torch.nn.functional.normalize(n, dim=1)
        for a, az in enumerate(azimuths):
            c, sn = math.cos(math.radians(az)), math.sin(math.radians(az))
            right = pts.new_tensor([c, 0.0, -sn])
            front = pts.new_tensor([sn, 0.0, c])  # towards the camera
            px = ((pts @ right) / half * 0.5 + 0.5) * size
            py = (0.5 - pts[:, 1] / half * 0.5) * size
            depth = (0.5 - (pts @ front) / (4 * half)).clamp(0, 1)
            key = (depth.double() * (2**30 - 1)).long() * num_points + torch.arange(num_points, device=device)
            buf = torch.full((size * size,), torch.iinfo(torch.int64).max, device=device, dtype=torch.int64)
            for dx, dy in offs:
                x, y = px.long() + dx, py.long() + dy
                ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
                buf.scatter_reduce_(0, (y * size + x)[ok], key[ok], "amin")
            hit = buf != torch.iinfo(torch.int64).max
            idx = buf[hit] % num_points
            shade = 0.55 + 0.45 * (n[idx] @ front).abs()
            img = torch.ones((size * size, 3), device=device)
            img[hit] = colors_t[idx] * shade[:, None]
            out[t, a] = (img.clamp(0, 1) * 255).byte().reshape(size, size, 3).cpu().numpy()
    return out


def compose(frames, views, panel, azimuths):
    """Input video on the left, the four views in a 2x2 grid on the right: (T, H, 2H, 3) uint8."""
    import cv2

    half = panel // 2
    sheet = np.full((len(views), panel, panel * 2, 3), 255, dtype=np.uint8)
    for t in range(len(views)):
        f = frames[t]
        h, w = f.shape[:2]
        k = panel / max(h, w)
        nw, nh = max(1, round(w * k)), max(1, round(h * k))
        f = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)
        y0, x0 = (panel - nh) // 2, (panel - nw) // 2
        sheet[t, y0:y0 + nh, x0:x0 + nw] = f
        for i, az in enumerate(azimuths):
            y, x = (i // 2) * half, panel + (i % 2) * half
            sheet[t, y:y + half, x:x + half] = views[t, i]
            cv2.putText(sheet[t], f"view {az}", (x + 8, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (90, 90, 90), 1, cv2.LINE_AA)
    return sheet
