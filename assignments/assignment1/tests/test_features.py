import pytest
from src.features import describe_feature


def test_describes_direction_and_quantity():
    """Feature names are turned into plain descriptions."""
    assert (
        describe_feature("Fwd Packet Length Std")
        == "spread of packet size in bytes, forward direction"
    )
    assert describe_feature("Bwd IAT Max") == "longest gap between packets, backward direction"
    assert describe_feature("RST Flag Count") == "TCP RST flag, as counted by CICFlowMeter"


def test_unknown_feature_is_an_error():
    """An unknown column fails loudly."""
    with pytest.raises(KeyError):
        describe_feature("Mystery Column")
