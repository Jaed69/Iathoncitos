import torch

from downscaling import pretrained


def _net(arch, **kw):
    static, grid = torch.randn(9, 70, 35), torch.rand(70, 35, 2) * 2 - 1
    return pretrained.PretrainedNet(3, static, grid, arch=arch, pretrained=False, wc=8, w=8, n_map=2, **kw)


def test_forward_shape_and_zero_residual_at_init_for_a_resnet_and_a_convnext():
    for arch in ("resnet18", "convnext_atto"):
        net = _net(arch)
        out = net(torch.randn(2, 3, 17, 13, 4), torch.tensor([0, 9]), torch.randn(2, 70, 35, 4), torch.randn(2, 2, 17, 13))
        assert out.shape == (2, 70, 35, 4) and float(out.detach().abs().max()) == 0.0   # zero-initialised head


def test_frozen_batchnorm_keeps_its_statistics_in_train_mode_and_the_first_stage_can_be_frozen():
    net = _net("resnet18", freeze_stages=1)
    net.train()
    bn = [m for m in net.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert bn and all(not m.training for m in bn)
    frozen = [n for n, p in net.encoder.named_parameters() if not p.requires_grad]
    assert frozen and all(n.startswith(("conv1", "bn1")) for n in frozen[:2])
    assert any(p.requires_grad for p in net.encoder.parameters())


def _static():
    from downscaling import data
    try:
        return data.load()["static"]
    except FileNotFoundError:
        import pytest
        pytest.skip("competition data not available")


def test_config_arch_selects_the_pretrained_net_and_the_default_stays_the_plain_unet():
    from downscaling import pipeline
    from downscaling.model import DownscaleNet
    static = _static()
    plain = pipeline.make_model(pipeline.Config(wc=8, w=8, n_map=2), static, "cpu")
    assert type(plain) is DownscaleNet
    net = pipeline.make_model(pipeline.Config(wc=8, w=8, n_map=2, arch="convnext_atto"), static, "cpu")   # no download
    assert isinstance(net, pretrained.PretrainedNet)


def test_encoder_trains_at_a_lower_learning_rate_and_a_plain_net_has_one_group():
    from downscaling import pipeline
    static = _static()
    cfg = pipeline.Config(wc=8, w=8, n_map=2, arch="convnext_atto", enc_lr_mult=0.25, lr=1e-3)
    net = pipeline.make_model(cfg, static, "cpu")
    groups = pipeline.param_groups(net, cfg)
    enc = {id(p) for p in net.encoder.parameters()}
    assert [g["lr"] for g in groups] == [0.25e-3, 1e-3]
    assert all(id(p) in enc for p in groups[0]["params"]) and not any(id(p) in enc for p in groups[1]["params"])
    assert sum(len(g["params"]) for g in groups) == len(list(net.parameters()))
    cfg0 = pipeline.Config(wc=8, w=8, n_map=2, lr=1e-3)
    g0 = pipeline.param_groups(pipeline.make_model(cfg0, static, "cpu"), cfg0)
    assert len(g0) == 1 and g0[0]["lr"] == 1e-3


def test_use_hook_builds_an_optimizer_and_scheduler_that_step_with_the_encoder_at_the_lower_rate():
    from downscaling import pipeline
    static = _static()
    cfg = pipeline.Config(wc=8, w=8, n_map=2, lr=1e-3)                  # experiments leave cfg.arch unset
    with pretrained.use("convnext_atto", enc_lr_mult=0.5, pretrained=False):
        net = pipeline.make_model(cfg, static, "cpu", pretrained=True)   # the call fit_stage2 makes
        assert isinstance(net, pretrained.PretrainedNet)
        opt = torch.optim.AdamW(pipeline.param_groups(net, cfg), lr=cfg.lr, weight_decay=cfg.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=4)
        assert [g["max_lr"] for g in opt.param_groups] == [0.5e-3, 1e-3]
        opt.step()
        sched.step()
    assert type(pipeline.make_model(cfg, static, "cpu")) is not pretrained.PretrainedNet   # hook removed on exit


def test_missing_pretrained_weights_fail_with_a_clear_message(monkeypatch):
    import pytest

    def boom(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(pretrained.timm, "create_model", boom)
    with pytest.raises(RuntimeError, match="ImageNet weights of resnet18"):
        pretrained.PretrainedNet(
            3, torch.randn(9, 70, 35), torch.rand(70, 35, 2), arch="resnet18", pretrained=True, wc=8, w=8, n_map=2)


def test_backbone_input_size_is_a_parameter_and_the_default_stays_the_module_size():
    assert _net("resnet18").size == pretrained.SIZE
    net = _net("resnet18", size=(224, 128))
    out = net(torch.randn(2, 3, 17, 13, 4), torch.tensor([0, 9]), torch.randn(2, 70, 35, 4), torch.randn(2, 2, 17, 13))
    assert net.size == (224, 128) and out.shape == (2, 70, 35, 4)


def test_use_hook_passes_the_backbone_size_to_the_net():
    from downscaling import pipeline
    static = _static()
    cfg = pipeline.Config(wc=8, w=8, n_map=2)
    with pretrained.use("convnext_atto", pretrained=False, size=(224, 128)):
        assert pipeline.make_model(cfg, static, "cpu", pretrained=True).size == (224, 128)
    with pretrained.use("convnext_atto", pretrained=False):
        assert pipeline.make_model(cfg, static, "cpu", pretrained=True).size == pretrained.SIZE
