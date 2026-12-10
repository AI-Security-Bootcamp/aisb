"""Compatibility checks that require neither the SDK nor a connected scope."""

from unittest.mock import Mock, call

import pytest

from capture_scope import PICO_NOT_SUPPORTED_BY_THIS_DEVICE, disable_digital_ports


def test_mso_disables_both_digital_ports():
    library = Mock()
    library.psospaSetDigitalPortOff.return_value = 0
    assert disable_digital_ports(library, 7) is True
    assert library.psospaSetDigitalPortOff.call_args_list == [call(7, 128), call(7, 129)]


def test_analog_only_scope_does_not_require_mso_ports():
    library = Mock()
    library.psospaSetDigitalPortOff.return_value = PICO_NOT_SUPPORTED_BY_THIS_DEVICE
    assert disable_digital_ports(library, 7) is False
    library.psospaSetDigitalPortOff.assert_called_once_with(7, 128)


@pytest.mark.parametrize("statuses", [[0x113], [0, 0x113], [0x3], [0, 0x3]])
def test_other_driver_errors_still_stop_acquisition(statuses):
    library = Mock()
    library.psospaSetDigitalPortOff.side_effect = statuses
    with pytest.raises(RuntimeError, match="psospaSetDigitalPortOff"):
        disable_digital_ports(library, 7)
