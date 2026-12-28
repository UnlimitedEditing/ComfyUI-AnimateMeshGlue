"""ComfyUI nodes around facebookresearch/ActionMeshV2 ({video + 3D} -> 4D, meshes only).

  AnimateMeshInputs  video file/URL + smuggled-GLB PNG chunks -> frames, fps, mesh path
  AnimateMeshRun     frames + subject mask + mesh path -> animated GLB path, preview frames

The mesh path never needs a compiled package (diso / gsplat / pytorch3d).
ActionMeshV2 is under the FAIR Noncommercial Research License, see LICENSE.txt.
"""

import glob
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
from PIL import Image

import folder_paths

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "vendor")
EXAMPLE = os.path.join(HERE, "example")
EXAMPLE_FPS = 12.0
MIN_FRAMES = 16  # ActionMeshV2 generates windows of 16
AZIMUTHS = (0, 90, 180, 270)


def log(msg):
    print(f"[AnimateMesh] {msg}", flush=True)


# ---------------------------------------------------------------- inputs

def _fetch(ref, suffix):
    """Local path of an input: a URL, an absolute path, or a file name in ComfyUI's input folder."""
    ref = ref.strip()
    if ref.startswith(("http://", "https://")):
        import requests

        fd, path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, "wb") as fh, requests.get(ref, timeout=120, stream=True) as r:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 16):
                fh.write(chunk)
        return path
    if os.path.isfile(ref):
        return ref
    path = folder_paths.get_annotated_filepath(ref)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"input file not found on the runner: {ref}")
    return path


def _read_video(path, max_frames, fps):
    """uint8 (T, H, W, 3) frames resampled to ``fps`` (0 = the clip's own rate), and the rate used."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open the video {os.path.basename(path)}")
    src = cap.get(cv2.CAP_PROP_FPS)
    src = src if src and 1 <= src <= 240 else 24.0
    fps = min(float(fps), src) if fps and fps > 0 else src  # never invent frames
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= round(len(frames) * src / fps):
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    if not frames:
        raise RuntimeError("no frames could be read from the video")
    return np.stack(frames), fps


def _mesh_from_pngs(paths):
    """GLB bytes from Meshsmuggler PNG chunk(s) ("M3DS" container)."""
    from .smuggle import MAGIC, reconstruct_from_arrays

    arrays = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    # trellis2-native also returns its colour map as an ordinary picture, in no fixed order: skip anything that is not model data
    chunks = [a for a in arrays if a.reshape(-1)[:len(MAGIC)].tobytes() == MAGIC]
    if len(chunks) < len(arrays):
        log(f"skipped {len(arrays) - len(chunks)} picture(s) that hold no model data")
    if not chunks:
        raise ValueError("none of the pictures holds 3D model data. Send the noise-like PNG(s) from trellis2-native, "
                         "as the original files: a resized or re-compressed copy does not work")
    return reconstruct_from_arrays(chunks)[0]


class AnimateMeshInputs:
    @classmethod
    def INPUT_TYPES(cls):
        s = ("STRING", {"default": ""})
        return {"required": {
            "video": s,
            "mesh_1": s, "mesh_2": s, "mesh_3": s, "mesh_4": s,
            "max_frames": ("INT", {"default": 96, "min": MIN_FRAMES, "max": 480}),
            "fps": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 60.0}),
        }}

    RETURN_TYPES = ("IMAGE", "FLOAT", "STRING")
    RETURN_NAMES = ("frames", "fps", "mesh_path")
    FUNCTION = "load"
    CATEGORY = "AnimateMesh"

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan")

    def load(self, video, mesh_1, mesh_2, mesh_3, mesh_4, max_frames, fps):
        chunks = [m for m in (mesh_1, mesh_2, mesh_3, mesh_4) if (m or "").strip()]
        video = (video or "").strip()
        log(f"video={video!r} mesh={chunks!r}")
        if not video and not chunks:
            log("no inputs: running the built-in kangaroo example")
            frames = []
            for p in sorted(glob.glob(os.path.join(EXAMPLE, "kangaroo", "*")))[:max_frames]:
                im = Image.open(p).convert("RGBA")
                bg = Image.new("RGBA", im.size, "white")
                frames.append(np.asarray(Image.alpha_composite(bg, im).convert("RGB")))
            frames, rate = np.stack(frames), EXAMPLE_FPS
            mesh_path = os.path.join(EXAMPLE, "kangaroo.glb")
        else:
            if not video:
                raise ValueError("a 3D model was given but no video: attach the motion video as /video1:")
            if not chunks:
                raise ValueError("a video was given but no 3D model: attach the model's PNG chunk(s) as /image1: (and /image2: ...)")
            frames, rate = _read_video(_fetch(video, ".mp4"), max_frames, fps)
            paths = [_fetch(c, ".bin") for c in chunks]
            with open(paths[0], "rb") as fh:
                magic = fh.read(4)
            if magic == b"glTF":
                mesh_path = os.path.join(tempfile.mkdtemp(), "mesh.glb")
                shutil.copyfile(paths[0], mesh_path)
            else:
                data = _mesh_from_pngs(paths)
                if data[:4] != b"glTF":
                    raise ValueError("the PNG does not hold a GLB model (use trellis2-native mode 0, 1 or 2 output)")
                mesh_path = os.path.join(tempfile.mkdtemp(), "mesh.glb")
                with open(mesh_path, "wb") as fh:
                    fh.write(data)
        if len(frames) < MIN_FRAMES:
            raise ValueError(f"the video has {len(frames)} frames at {rate:g} fps; at least {MIN_FRAMES} are needed "
                             "(raise /fps or use a longer clip)")
        log(f"{len(frames)} frames {frames.shape[2]}x{frames.shape[1]} at {rate:g} fps; "
            f"mesh {os.path.getsize(mesh_path) / 1e6:.1f} MB")
        return (torch.from_numpy(frames.astype(np.float32) / 255.0), float(rate), mesh_path)


# ---------------------------------------------------------------- model

def _import_vendor():
    if VENDOR not in sys.path:
        sys.path.insert(0, VENDOR)
    from actionmeshv2.pipeline import ActionMeshV2, ActionMeshV2Config

    return ActionMeshV2, ActionMeshV2Config


WEIGHTS = {  # folder under models/animatemesh -> (repo, path in the repo)
    "actionmeshv2/motion_diffusion_model/model.safetensors": ("facebook/ActionMeshV2", "motion_diffusion_model/model.safetensors"),
    "actionmeshv2/mesh/decoupler/model.safetensors": ("facebook/ActionMeshV2", "mesh/decoupler/model.safetensors"),
    "triposg/vae/diffusion_pytorch_model.safetensors": ("VAST-AI/TripoSG", "vae/diffusion_pytorch_model.safetensors"),
    "dinov2/model.safetensors": ("facebook/dinov2-large", "model.safetensors"),
}


def _weights_root():
    """A private folder with the bundled configs and links to the staged weights (the models
    folder can be shared and read-only, so nothing is written there)."""
    staged = os.path.join(folder_paths.models_dir, "animatemesh")
    root = tempfile.mkdtemp(prefix="animatemesh_")
    for rel, (repo, name) in WEIGHTS.items():
        folder = os.path.join(root, *rel.split("/")[:-1])
        os.makedirs(folder, exist_ok=True)
        for config in glob.glob(os.path.join(HERE, "configs", *rel.split("/")[:-1], "*.json")):
            shutil.copyfile(config, os.path.join(folder, os.path.basename(config)))
        source = os.path.join(staged, *rel.split("/"))
        if not os.path.isfile(source):
            log(f"NOT STAGED, downloading in-run: {rel}")
            from huggingface_hub import hf_hub_download

            source = hf_hub_download(repo, name)
        os.symlink(os.path.realpath(source), os.path.join(folder, rel.split("/")[-1]))
    return root


def _usable_glb(path):
    """The GLB itself if ActionMeshV2 can animate it as is (this keeps its materials byte for
    byte), else a copy flattened to one mesh with its transforms applied."""
    import trimesh
    from actionmeshv2.representations.mesh.export import check_glb

    with open(path, "rb") as fh:
        data = fh.read()
    try:
        check_glb(data)
        return path
    except ValueError as e:
        log(f"GLB needs flattening: {e}")
    mesh = trimesh.load(path, force="mesh", process=False)
    out = os.path.join(tempfile.mkdtemp(), "flat.glb")
    mesh.export(out)
    with open(out, "rb") as fh:
        check_glb(fh.read())
    return out


def _outer_surface_only(representation):
    """Hollow models: let only the outer skin drive the motion (see shell.py)."""
    from .shell import keep_outer

    load = representation.load

    def outer(asset):
        ref = load(asset)
        hidden = keep_outer(ref, representation.device)
        if hidden:
            log(f"hollow model: {hidden:.0%} of the surface is hidden inside, it follows the outer skin")
        return ref

    representation.load = outer


def _turn_reference(representation, degrees):
    """Make ``representation.load`` turn the reference about +Y in the model frame only: the
    motion model sees the turned mesh, the output keeps the orientation of the input GLB."""
    load = representation.load
    a = math.radians(degrees)
    m = torch.eye(4, dtype=torch.float64)
    m[0, 0] = m[2, 2] = math.cos(a)
    m[0, 2], m[2, 0] = math.sin(a), -math.sin(a)

    def turned(asset):
        ref = load(asset)
        # turning can push corners out of the model box: shrink back into it
        mesh = ref.mesh.copy()
        mesh.apply_transform(m.numpy())
        k = representation.config.box_extent / max(1e-9, float(np.abs(mesh.vertices).max()))
        scale = torch.diag(torch.tensor([k, k, k, 1.0], dtype=torch.float64))
        mesh.apply_transform(scale.numpy())
        ref.mesh = mesh
        ref.points = representation._points(mesh)
        ref.model_from_asset = scale @ m @ ref.model_from_asset
        return ref

    representation.load = turned


def _bridge_loose_pieces(representation):
    """Make the deformation carry loose pieces along with the body (see bridge.py)."""
    from .bridge import bridge_edges

    deformation = representation.config.deformation
    solve = type(deformation).solve

    def solve_bridged(vertices, edges, node_indices, positions, rotations):
        edges, pieces = bridge_edges(vertices, np.asarray(edges), node_indices.cpu().numpy())
        if pieces:
            log(f"{pieces} loose piece(s) tied to the body")
        return solve(deformation, vertices, edges, node_indices, positions, rotations)

    deformation.solve = solve_bridged


class AnimateMeshRun:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "frames": ("IMAGE",),
            "mask": ("MASK",),
            "mesh_path": ("STRING", {"default": "", "forceInput": True}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 60.0}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
            "steps": ("INT", {"default": 15, "min": 4, "max": 50}),
            "guidance": ("FLOAT", {"default": 1.4, "min": 1.0, "max": 5.0, "step": 0.1}),
            "turn_degrees": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0}),
            "smoothing": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 5.0, "step": 0.1}),
            "preview_width": ("INT", {"default": 1280, "min": 0, "max": 16384}),
            "preview_height": ("INT", {"default": 640, "min": 0, "max": 16384}),
        }}

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("glb_path", "preview")
    FUNCTION = "run"
    CATEGORY = "AnimateMesh"

    def run(self, frames, mask, mesh_path, fps, seed, steps, guidance, turn_degrees, smoothing,
            preview_width, preview_height):
        import comfy.model_management as mm

        t0 = time.perf_counter()
        mm.unload_all_models()
        mm.soft_empty_cache()
        with torch.inference_mode(False), torch.no_grad():
            path, sheet = animate(
                (frames.cpu().numpy() * 255).round().astype(np.uint8), mask.cpu().numpy(), mesh_path, fps,
                seed, steps, guidance, turn_degrees, smoothing, preview_width, preview_height,
                mm.get_torch_device())
        log(f"node done in {time.perf_counter() - t0:.1f} s")
        return (path, torch.from_numpy(sheet.astype(np.float32) / 255.0))


def animate(rgb, mask, mesh_path, fps, seed, steps, guidance, turn, smoothing, pw, ph, device, pipeline=None):
    ActionMeshV2, Config = _import_vendor()
    from actionmeshv2.video import preprocess_frames

    if len(mask) != len(rgb):
        raise ValueError(f"{len(rgb)} frames but {len(mask)} masks")
    alpha = (mask > 0.5).astype(np.uint8) * 255
    cover = (alpha > 0).mean((1, 2))
    log(f"subject covers {cover.min():.1%}..{cover.max():.1%} of the frame")
    if cover.min() < 0.002:
        raise ValueError(f"no subject found in frame {int(cover.argmin())}: use a clip with the subject always "
                         "in view on a plain background")
    rgba = [Image.fromarray(np.dstack([f, a])) for f, a in zip(rgb, alpha)]
    images = preprocess_frames(rgba, lambda im: im)

    if pipeline is None:
        root = _weights_root()
        pipeline = ActionMeshV2(
            os.path.join(root, "actionmeshv2"), os.path.join(root, "dinov2"), os.path.join(root, "triposg"),
            "mesh", device,
            Config(seed=int(seed), num_steps=int(steps), guidance_scale=float(guidance)))
    pipeline.representation.config.smoothing = float(smoothing)
    _bridge_loose_pieces(pipeline.representation)
    _outer_surface_only(pipeline.representation)
    if turn % 360:
        _turn_reference(pipeline.representation, turn)
    animation = pipeline.animate(images, asset=_usable_glb(mesh_path))

    moved = float(np.linalg.norm(animation.vertices - animation.vertices[:1], axis=-1).max(1).max())
    size = float(np.linalg.norm(np.ptp(animation.vertices[0], axis=0)))
    log(f"largest vertex movement: {moved / size:.1%} of the model's size")
    if not np.isfinite(animation.vertices).all():
        raise RuntimeError("the animation has invalid (NaN) vertices")

    out_dir = tempfile.mkdtemp(dir=folder_paths.get_temp_directory() if os.path.isdir(folder_paths.get_temp_directory()) else None)
    animation.save(out_dir, fps=float(fps))
    glb = os.path.join(out_dir, "animated.glb")
    log(f"animated.glb {os.path.getsize(glb) / 1e6:.1f} MB")

    from .preview import compose, render_views

    t = time.perf_counter()
    panel = min(1024, max(256, min(ph or 640, (pw // 2) or 640))) // 4 * 4
    views = render_views(animation.mesh, animation.vertices, panel // 2, AZIMUTHS, device)
    sheet = compose(rgb, views, panel, AZIMUTHS)
    log(f"preview {time.perf_counter() - t:.1f} s")
    return glb, sheet


NODE_CLASS_MAPPINGS = {"AnimateMeshInputs": AnimateMeshInputs, "AnimateMeshRun": AnimateMeshRun}
NODE_DISPLAY_NAME_MAPPINGS = {"AnimateMeshInputs": "Animate Mesh: Inputs", "AnimateMeshRun": "Animate Mesh: ActionMeshV2"}
