"""trainable_ops.py: differentiable voxel pool and bf16 deformable attention match references (CUDA only)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="custom ops need CUDA")


def test_voxel_pool_depth_forward_and_grads_match_dense_reference():
    from ptw_risk.perception.trainable_ops import voxel_pool_depth

    torch.manual_seed(0)
    B, N, C, D, H, W, X, Y, Z = 1, 2, 8, 5, 4, 6, 7, 7, 3
    feats = torch.randn(B, N, C, H, W, device="cuda", requires_grad=True)
    depth = torch.rand(B * N, D, H, W, device="cuda", requires_grad=True)
    shape = (B, N, 1, D, H, W)
    coords = torch.stack([torch.zeros(shape, dtype=torch.int32), torch.randint(0, X, shape, dtype=torch.int32),
                          torch.randint(0, Y, shape, dtype=torch.int32), torch.randint(0, Z, shape, dtype=torch.int32)],
                         -1).cuda()
    mask = torch.rand(shape, device="cuda") > 0.3
    out = voxel_pool_depth(feats, depth, coords, mask, B, X, Y, Z)

    contrib = depth.view(B, N, D, H, W)[..., None] * feats.permute(0, 1, 3, 4, 2)[:, :, None]
    idx = coords[:, :, 0][mask[:, :, 0]].long()
    ref = torch.zeros(B, 1, X, Y, Z, C, device="cuda").index_put(
        (idx[:, 0], torch.zeros_like(idx[:, 0]), idx[:, 1], idx[:, 2], idx[:, 3]), contrib[mask[:, :, 0]],
        accumulate=True)
    assert torch.allclose(out, ref, atol=1e-5)
    weights = torch.randn_like(out)
    got = torch.autograd.grad((out * weights).sum(), [feats, depth])
    want = torch.autograd.grad((ref * weights).sum(), [feats, depth])
    for g, w in zip(got, want):
        assert torch.allclose(g, w, atol=1e-5)


def test_ms_deform_attn_grads_match_pytorch_reference():
    from qwen_drive_perception.attention import multi_scale_deformable_attn_pytorch
    from ptw_risk.perception.trainable_ops import ms_deform_attn_bf16_forward

    torch.manual_seed(0)
    bs, heads, ch, nq, levels, points = 1, 2, 32, 10, 2, 4
    shapes = torch.tensor([[8, 8], [4, 4]], device="cuda")
    start = torch.tensor([0, 64], device="cuda")
    value = torch.randn(bs, 80, heads, ch, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    loc = torch.rand(bs, nq, heads, levels, points, 2, device="cuda", requires_grad=True)
    attn = torch.softmax(torch.randn(bs, nq, heads, levels * points, device="cuda"), -1)
    attn = attn.view(bs, nq, heads, levels, points).requires_grad_()
    out = ms_deform_attn_bf16_forward(value, shapes, start, loc, attn, 64)
    ref = multi_scale_deformable_attn_pytorch(value.float(), shapes, loc, attn)
    assert (out.float() - ref).abs().max() < 1e-2
    weights = torch.randn_like(ref)
    got = torch.autograd.grad((out.float() * weights).sum(), [value, loc, attn])
    want = torch.autograd.grad((ref * weights).sum(), [value, loc, attn])
    for g, w in zip(got, want):
        assert (g.float() - w).norm() / w.norm() < 1e-2
