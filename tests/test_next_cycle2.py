"""Opt-in Sparrow-Next options for Cycle 2: grafting must be exact, and the defaults must not move."""
import pytest
import torch

from sparrow.next_model import GRAFTABLE, NextConfig, SparrowNext, is_graft_only, load_next, save_next


def outputs(model, images):
    with torch.no_grad():
        out = model(images)
    return [out["one"][k].float() for k in ("logits", "boxes", "dfl", "coefficients")] + [out["prototypes"].float()]


def test_second_look_grafts_without_changing_any_prediction():
    torch.manual_seed(0)
    images = torch.rand(2, 3, 128, 128)
    base = SparrowNext(NextConfig(num_classes=5)).eval()
    grafted = SparrowNext(NextConfig(num_classes=5, box_align=8, box_align_hidden=16)).eval()
    missing, unexpected = grafted.load_state_dict(base.state_dict(), strict=False)
    assert missing and all("box_align" in key for key in missing) and is_graft_only(missing, unexpected)
    assert grafted.aux_head.box_align is None                       # training-only branch stays as it was
    for a, b in zip(outputs(base, images), outputs(grafted, images)):
        assert torch.equal(a, b)
    assert not is_graft_only(["backbone.stem.0.0.weight"], []) and not is_graft_only([], ["anything"])
    assert "box_align" in GRAFTABLE


def test_second_look_learns_deploys_and_round_trips(tmp_path):
    torch.manual_seed(1)
    images = torch.rand(2, 3, 128, 128)
    model = SparrowNext(NextConfig(num_classes=5, box_align=8, box_align_hidden=16))
    reference = [t.clone() for t in outputs(model.eval(), images)]
    for module in model.head.box_align:
        torch.nn.init.normal_(module.out.weight, std=0.05)
    moved = outputs(model.eval(), images)
    assert not torch.equal(moved[1], reference[1]) and not torch.equal(moved[3], reference[3])
    assert torch.equal(moved[2], reference[2]) and torch.equal(moved[4], reference[4])   # raw distances, prototypes untouched
    model.train()
    out = model(images)
    (out["one"]["boxes"].sum() + out["one"]["logits"].sum() + out["one"]["coefficients"].sum()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.head.box_align.parameters())
    assert model.backbone.stem[0][0].weight.grad.abs().sum() > 0
    model.eval()
    for a, b in zip(outputs(model, images), outputs(model.deploy(), images)):
        assert torch.allclose(a, b, atol=2e-3, rtol=1e-3)
    save_next(tmp_path / "model.pt", model, {"epoch": 0})
    loaded, payload = load_next(tmp_path / "model.pt")
    assert payload["config"]["box_align"] == 8 and loaded.head.box_align is not None
    for a, b in zip(outputs(model, images), outputs(loaded, images)):
        assert torch.equal(a, b)


def test_distance_scale_cap_and_validation():
    torch.manual_seed(2)
    images = torch.rand(1, 3, 128, 128)
    base = SparrowNext(NextConfig(num_classes=5)).eval()
    with torch.no_grad():
        base.head.box_scale.fill_(3.0)
    capped = SparrowNext(NextConfig(num_classes=5, box_scale_max=(1.5, 2.5, 4.0))).eval()
    capped.load_state_dict(base.state_dict())
    with torch.no_grad():
        free, limited = base(images)["one"], capped(images)["one"]
    assert torch.allclose(free["box_scale"], torch.full((3, 1, 4), 3.0))
    assert torch.allclose(limited["box_scale"][:, 0, 0], torch.tensor([1.5, 2.5, 3.0]))
    p3 = slice(0, 16 * 16)                                           # stride-8 locations of a 128-pixel input
    size = lambda o: (o["boxes"][0, p3, 2:] - o["boxes"][0, p3, :2]).mean()
    assert size(limited) < size(free)                               # a smaller scale means shorter reach at that level
    assert torch.equal(free["boxes"][0, -4 * 4:], limited["boxes"][0, -4 * 4:])   # P5 is below its cap: unchanged
    for bad in ((1.0, 2.0), (0.1, 2.0, 3.0)):
        with pytest.raises(ValueError):
            NextConfig(box_scale_max=bad)
    with pytest.raises(ValueError):
        NextConfig(box_align=-1)
