import torch
import torch.nn.functional as F

from sam3.model.maskformer_segmentation import (
    BoundaryRefinementAdapter,
    MultiScaleFusionAdapter,
)
from sam3.train.loss.loss_fns import BoundaryTopologyCriterion, CORE_LOSS_KEY


def test_multiscale_fusion_adapter_matches_concat_conv_and_backpropagates():
    torch.manual_seed(0)
    adapter = MultiScaleFusionAdapter(hidden_dim=16)
    curr = torch.randn(2, 16, 8, 7, requires_grad=True)
    prev = torch.randn(2, 16, 8, 7, requires_grad=True)

    expected_residual = F.conv2d(
        torch.cat([curr, prev], dim=1),
        adapter.fusion[0].weight,
        adapter.fusion[0].bias,
    )
    for layer in adapter.fusion[1:]:
        expected_residual = layer(expected_residual)
    expected = curr + prev + adapter.residual_scale * expected_residual

    actual = adapter(curr, prev)

    assert torch.allclose(actual, expected, atol=1e-6)
    actual.mean().backward()
    assert curr.grad is not None
    assert prev.grad is not None
    assert adapter.fusion[0].weight.grad is not None
    assert adapter.residual_scale.grad is not None


def test_query_conditioned_boundary_adapter_shapes_and_gradients():
    torch.manual_seed(0)
    adapter = BoundaryRefinementAdapter(hidden_dim=16)
    pixel_embed = torch.randn(2, 16, 12, 10, requires_grad=True)
    obj_queries = torch.randn(2, 4, 16, requires_grad=True)

    enhanced, boundaries, residuals = adapter(pixel_embed, obj_queries)
    coarse_masks = torch.randn(2, 4, 12, 10, requires_grad=True)
    refined_masks = adapter.refine_masks(coarse_masks, residuals)

    assert enhanced.shape == pixel_embed.shape
    assert boundaries.shape == (2, 4, 12, 10)
    assert residuals.shape == boundaries.shape
    assert refined_masks.shape == coarse_masks.shape

    (boundaries.mean() + refined_masks.mean()).backward()
    assert obj_queries.grad is not None
    assert pixel_embed.grad is not None
    assert adapter.mask_residual_scale.grad is not None


def test_boundary_topology_criterion_prefers_correct_boundaries():
    criterion = BoundaryTopologyCriterion(
        weight_dict={
            "loss_boundary": 1.0,
            "loss_boundary_dice": 1.0,
            "loss_cldice": 1.0,
        },
        boundary_width=1,
        cldice_iterations=3,
    )
    target_mask = torch.zeros(1, 16, 16)
    target_mask[:, 4:12, 7:9] = 1.0
    target_boundary = criterion._mask_boundaries(target_mask.unsqueeze(1)).squeeze(1)

    indices = (
        torch.tensor([0], dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
        torch.tensor([0], dtype=torch.long),
    )
    targets = {
        "masks": target_mask,
        "is_valid_mask": torch.tensor([True]),
    }
    good_outputs = {
        "pred_masks": (target_mask * 12.0 - 6.0).unsqueeze(0),
        "pred_boundaries": (target_boundary * 12.0 - 6.0).unsqueeze(0),
    }
    bad_outputs = {
        "pred_masks": (-target_mask * 12.0 + 6.0).unsqueeze(0),
        "pred_boundaries": (-target_boundary * 12.0 + 6.0).unsqueeze(0),
    }

    good = criterion(good_outputs, targets, indices, num_boxes=1)
    bad = criterion(bad_outputs, targets, indices, num_boxes=1)

    assert good[CORE_LOSS_KEY] < bad[CORE_LOSS_KEY]
    assert good["boundary_f1"] > bad["boundary_f1"]
    assert good["cldice_score"] > bad["cldice_score"]
