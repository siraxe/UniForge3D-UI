"""Verify the installed packages and exercise the inference kernels before loading weights."""
import os

# Keep the convolution smoke test from writing to the user's tuning cache.
os.environ["FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE"] = "0"

from kandinsky3d import Kandinsky3DGeometryPipeline
import torch
import trimesh
import diffusers
import flex_gemm, triton, igl, mapbox_earcut, cv2
import libmesh, libsparse, librope, librepair_ops
from kandinsky3d.nn.dit import inference_stack as dit
from kandinsky3d.nn.vae import inference_stack as vae
from kandinsky3d.nn.vae.inference_stack import FlexConv3d
from kandinsky3d.nn.layers.common import layer_norm, rms_norm, swiglu
from kandinsky3d.ops import decode_ops, grid, mesh, rope
import torch.nn.functional as F

print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
print("Allocator", os.getenv("PYTORCH_CUDA_ALLOC_CONF"), "FlexGEMM cache", flex_gemm.AUTOTUNE_CACHE_PATH)
print("DiT", dit._dit_flash_pref, "VAE", vae._vae_flash_pref)

torch.manual_seed(42)
def check(x,y):
    torch.testing.assert_close(x,y,atol=0.003,rtol=0.003)
with torch.no_grad():
    assert all(hasattr(librope, op) for op in ("rms_norm", "layer_norm", "swiglu")), "Rebuild kandinsky3d/ops"
    cu = torch.tensor([0,64],device='cuda',dtype=torch.int32)
    for d in (48,64,96,144):
        q,k,v = torch.randn(3,64,4,d,device='cuda',dtype=torch.float16)
        ref = F.scaled_dot_product_attention(*(x.float().transpose(0,1) for x in (q,k,v))).transpose(0,1).half()
        ids = torch.arange(len(q), device=q.device)
        check(vae.sp.sparse_windowed_sdp(torch.stack((q,k,v),1),ids,ids,cu,64),ref)
        check(vae.flash_cross(q[None],k[None],v[None])[0],ref)
        layout = dit.BranchLayout.build(q[None], [k[:5]])
        obj, cfg = dit.paired_attention(q,k,v,q,k[:5],v[:5],layout)
        check(obj, ref)
        check(cfg, F.scaled_dot_product_attention(
            *(x.float().transpose(0, 1) for x in (q, k[:5], v[:5]))).transpose(0, 1).half())
        axes = 2 if d == 64 else 3
        pos = torch.randn(1, len(q), axes, device=q.device)
        tables = {}
        rotated = rope.rope_nd(q[None], pos, 256)
        for _ in range(2):
            check(dit.branch_rope(q[None], pos, 256, tables), rotated)
        assert len(tables) == 1
        # The DiT splits projections into strided head and feed-forward views.
        parts = torch.randn(17, 12, 2*d, device='cuda', dtype=torch.float16)
        gate, value = parts.chunk(2, dim=-1)
        check(rms_norm(gate), F.rms_norm(gate.float(), (d,), eps=1e-6).half())
        check(swiglu(gate, value), (F.silu(gate.float()) * value.float()).half())
        print('Attention, RMSNorm and SwiGLU passed',d)
    x = torch.randn(32,1152,device='cuda',dtype=torch.float16)
    w = torch.ones_like(x[0])
    for d in (96, 1152, 1728):
        z = torch.randn(17, 2*d, device="cuda", dtype=torch.float16)[:, :d]
        weight, bias = torch.randn_like(z[0]), torch.randn_like(z[0])
        check(layer_norm(z), F.layer_norm(z.float(), (d,), eps=1e-6).half())
        ref = F.layer_norm(z.float(), (d,), weight.float(), bias.float(), 1e-6).half()
        check(layer_norm(z, weight, bias), ref)
        check(layer_norm(z, weight.float(), bias.float()), ref)
    check(rms_norm(x,w,1e-6),F.rms_norm(x.float(),(1152,),w.float(),1e-6).half())
    check(swiglu(x,x),F.silu(x)*x)
    qkv = torch.randn(137, 3, 16, 48, device='cuda', dtype=torch.float16)
    ids = torch.arange(len(qkv), device=qkv.device)
    cu = torch.tensor([0, len(qkv)], device=qkv.device, dtype=torch.int32)
    mask = (ids[:, None] - ids).abs() <= 33
    ref = F.scaled_dot_product_attention(
        *(x.float().transpose(0, 1) for x in qkv.unbind(1)), attn_mask=mask).transpose(0, 1).half()
    check(vae.sp.sparse_windowed_sdp(qkv, ids, ids, cu, len(qkv), window=33), ref)
    if "kandi" in (dit._dit_flash_pref, vae._vae_flash_pref):
        check(librope.windowed_attention(qkv, 33), ref)
        for m, n, h, d in ((7471, 7471, 12, 96), (32768, 32768, 12, 144),
                           (262144, 7471, 24, 48), (262144, 32768, 24, 48)):
            q = torch.randn(m, h, d, device='cuda', dtype=torch.float16)
            k = torch.randn(n, h, d, device='cuda', dtype=torch.float16)
            v = torch.randn(n, 2*h, d, device='cuda', dtype=torch.float16)[:, :h]
            y = librope.attention(q, k, v)
            assert y is not None, "Rebuild kandinsky3d/ops for Kandinsky3D attention"
            # Check both ends without constructing the full attention matrix.
            rows = [0, 1, -2, -1]
            ref = F.scaled_dot_product_attention(q[rows].float().transpose(0, 1),
                                                 k.float().transpose(0, 1), v.float().transpose(0, 1))
            check(y[rows].transpose(0, 1), ref.half())
            assert librope.attention(q[:5], k, v) is None
            del q, k, v, y
        print('Kandinsky3D attention passed.')
    torch.cuda.synchronize()
print('Attention, LayerNorm, RMSNorm and SwiGLU passed.')

# Filtering inactive cubes must preserve vertex and triangle order. Shared
# vertices must also survive simplification across arbitrary chunk boundaries.
axis = torch.arange(32, device='cuda', dtype=torch.int32)
coords = torch.cartesian_prod(axis[:1], axis, axis, axis)
with torch.no_grad():
    conv = FlexConv3d(96).cuda().half().eval()
    features = torch.randn(len(coords), 96, device='cuda', dtype=torch.float16)
    result, _ = conv(features, coords, (1, 96, 32, 32, 32))
    assert result.shape == features.shape and torch.isfinite(result).all()
    print('FlexGEMM convolution passed.')
cubes = grid.sparse_cube_keys(coords, 1, 32)
keys, indices = decode_ops.fmc_corner_indices(coords, cubes, 1, 32, True)
points = grid.corner_keys_to_world(keys, 32, [-1.] * 3, [1.] * 3)
sdf = points.norm(dim=1) - 0.765
active = decode_ops.surface_cube_indices(cubes, keys, sdf, 32, 0.)
v, f = mesh.fmc(points, sdf, indices)
v2, f2 = mesh.fmc(points, sdf, active)
assert torch.equal(v, v2) and torch.equal(f, f2)
verts, faces = mesh._simplify_chunks(v, f.int(), 1001, len(f) // 2, 128, None, True)
sphere = trimesh.Trimesh(verts.cpu().numpy(), faces.cpu().numpy(), process=False)
assert 0 < len(faces) < len(f) and sphere.is_watertight and sphere.is_winding_consistent
assert sphere.euler_number == 2
print('Surface extraction and chunked simplification passed.')
