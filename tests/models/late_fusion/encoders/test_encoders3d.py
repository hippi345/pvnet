import torch

from pvnet.models.late_fusion.encoders.encoders3d import DefaultPVNet, ResConv3DNet


def _test_model_forward(batch, model_class, model_kwargs):
    model = model_class(**model_kwargs)
    y = model(batch)
    assert tuple(y.shape) == (2, model_kwargs["out_features"]), y.shape


def _test_model_backward(batch, model_class, model_kwargs):
    model = model_class(**model_kwargs)
    y = model(batch)
    # Backwards on sum drives sum to zero
    y.sum().backward()


# Test model forward on all models
def test_defaultpvnet_forward(satellite_batch_component, encoder_model_kwargs):
    _test_model_forward(satellite_batch_component, DefaultPVNet, encoder_model_kwargs)


def test_resconv3dnet_forward(satellite_batch_component, encoder_model_kwargs):
    _test_model_forward(satellite_batch_component, ResConv3DNet, encoder_model_kwargs)


# Test model backward on all models
def test_defaultpvnet_backward(satellite_batch_component, encoder_model_kwargs):
    _test_model_backward(satellite_batch_component, DefaultPVNet, encoder_model_kwargs)


def test_resconv3dnet_backward(satellite_batch_component, encoder_model_kwargs):
    _test_model_backward(satellite_batch_component, ResConv3DNet, encoder_model_kwargs)


def test_defaultpvnet_scalar_stride_matches_conv_output_size():
    """Integer stride applies to the time dimension; linear in_features must match conv output."""
    model = DefaultPVNet(
        sequence_length=8,
        image_size_pixels=24,
        in_channels=3,
        out_features=16,
        stride=2,
        padding=1,
    )
    batch = torch.randn(2, 3, 8, 24, 24)

    with torch.no_grad():
        conv_output = model.conv_layers(batch)
    assert model.final_block[0].in_features == conv_output[0].numel()

    output = model(batch)
    assert output.shape == (2, 16)
