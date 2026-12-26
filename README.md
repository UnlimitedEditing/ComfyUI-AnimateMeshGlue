# ComfyUI-AnimateMeshGlue

ComfyUI nodes that animate a 3D model so that it follows the motion of a video, with Meta's
[ActionMeshV2](https://github.com/facebookresearch/ActionMeshV2) ({video + 3D} to 4D, meshes only).
Input: a clip and a GLB posed like its first frame. Output: one animated GLB (glTF skin) that keeps the
model's topology, UVs and textures, plus a preview video.

**Non-commercial research use only.** ActionMeshV2 (code in `vendor/actionmeshv2`, the example in `example/`,
the weights, and the animations it produces) is under the FAIR Noncommercial Research License, see
[LICENSE.txt](LICENSE.txt). This repository is a derivative work distributed under the same terms.
`vendor/triposg` is from [TripoSG](https://github.com/VAST-AI-Research/TripoSG) (MIT, see its folder).

| Node | What it does |
|---|---|
| `AnimateMeshInputs` | Video file name / URL and a GLB (plain, or [Meshsmuggler](https://github.com/UnlimitedEditing/Meshsmuggler) PNG chunks) to frames, fps, mesh path. No inputs = the bundled kangaroo example |
| `AnimateMeshRun` | Frames + subject mask + mesh path to an animated GLB path and preview frames |

No compiled packages are needed (no diso, gsplat or pytorch3d).

Changes to the vendored ActionMeshV2 (commit faa3d3c): 3D Gaussians representation removed; two crash fixes from
upstream PR 3. Added here: loose pieces of a mesh are tied to the nearest surface so they follow the body (`bridge.py`).

Weights, under `ComfyUI/models/animatemesh/` (downloaded on first use if missing):
`actionmeshv2/motion_diffusion_model/model.safetensors` and `actionmeshv2/mesh/decoupler/model.safetensors` (facebook/ActionMeshV2),
`triposg/vae/diffusion_pytorch_model.safetensors` (VAST-AI/TripoSG), `dinov2/model.safetensors` (facebook/dinov2-large).
