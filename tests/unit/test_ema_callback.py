import torch

from genlab.callbacks.ema import EMACallback


class _Trainer:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.device = "cpu"


def test_ema_callback_updates_parameters_without_aliasing():
    model = torch.nn.Linear(2, 1, bias=False)
    trainer = _Trainer(model)
    callback = EMACallback(decay=0.5)

    with torch.no_grad():
        model.weight.fill_(2.0)
    callback.on_train_start(trainer)

    assert callback.ema_model is not None
    assert isinstance(callback.ema_model, torch.nn.Linear)
    ema_weight = callback.ema_model.weight

    with torch.no_grad():
        model.weight.fill_(4.0)
    callback.on_batch_end(trainer, {"data": torch.randn(1, 2)}, step=0)

    assert torch.allclose(ema_weight, torch.full_like(ema_weight, 3.0))
    assert ema_weight.requires_grad is False
    assert ema_weight.data_ptr() != model.weight.data_ptr()


def test_ema_callback_tracks_batchnorm_buffers():
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.BatchNorm2d(4))
    trainer = _Trainer(model)
    callback = EMACallback(decay=0.5)
    callback.on_train_start(trainer)

    model.train()
    model(torch.randn(8, 1, 8, 8))
    callback.on_batch_end(trainer, {"image": torch.randn(1, 1, 8, 8)}, step=0)

    assert callback.ema_model is not None
    assert isinstance(callback.ema_model, torch.nn.Sequential)
    live_bn = model[1]
    ema_bn = callback.ema_model[1]
    assert isinstance(live_bn, torch.nn.BatchNorm2d)
    assert isinstance(ema_bn, torch.nn.BatchNorm2d)
    assert live_bn.running_mean is not None
    assert live_bn.num_batches_tracked is not None
    assert ema_bn.running_mean is not None
    assert ema_bn.num_batches_tracked is not None
    assert not torch.allclose(ema_bn.running_mean, torch.zeros_like(ema_bn.running_mean))
    assert torch.allclose(ema_bn.running_mean, live_bn.running_mean * 0.5)
    assert torch.equal(ema_bn.num_batches_tracked, live_bn.num_batches_tracked)
