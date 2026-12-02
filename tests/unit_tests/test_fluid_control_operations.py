"""
Unit tests for fluid-control operations: dispense, aspirate, mix, get_status,
direct_command, eject_tips, pickup_tips.

All tests run without hardware — PGVA, VAEM, and ``sleep`` are mocked via the
``dispenser`` and ``pipettor_instance`` fixtures defined in ``conftest.py``.

Key mock invariants:
- ``pressure_control.set_output_pressure(pressure=X)`` updates shared state;
  ``get_output_pressure()`` returns that state, causing ``_wait_output_pressure``
  to resolve on its first poll iteration.
- ``valve_control.get_status()["Readiness"] == 0`` causes the dispense retry
  loop inside ``_handle_liquid`` to exit on the first call.
- ``sleep`` is a no-op so valve-timing waits are instantaneous.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from configurator import BuilderError

from fluid_control.fluid_control import OperationResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _set_pressure_values(mock_pressure) -> list[int]:
    """
    Collect all values passed to set_output_pressure (handles both
    positional and keyword call forms used in production code).
    """
    result = []
    for c in mock_pressure.set_output_pressure.call_args_list:
        result.append(c.args[0] if c.args else c.kwargs["pressure"])
    return result


def _controller_pair() -> tuple[MagicMock, MagicMock, MagicMock, MagicMock]:
    """Create injected controller doubles with explicit backend close APIs."""
    pressure = MagicMock()
    pressure_client = MagicMock()
    pressure._backend = SimpleNamespace(client=pressure_client)
    pressure_state = {"pressure": 0}
    pressure.set_output_pressure.side_effect = lambda pressure: pressure_state.update({"pressure": pressure})
    pressure.get_output_pressure.side_effect = lambda: pressure_state["pressure"]
    valve = MagicMock()
    valve_backend = MagicMock()
    valve._backend = valve_backend
    valve.get_status.return_value = {"Readiness": 0}
    return pressure, valve, pressure_client, valve_backend.close_client


# ---------------------------------------------------------------------------
# Dispense
# ---------------------------------------------------------------------------


class TestDispense:
    _DISPENSE_CMD = {1: {"volume": 100, "liquid_class": "water"}}

    def test_empty_command_raises_value_error(self, dispenser):
        with pytest.raises(ValueError, match="At least one channel command is required"):
            dispenser.dispense({})

    def test_returns_operation_result(self, dispenser):
        result = dispenser.dispense(self._DISPENSE_CMD)
        assert isinstance(result, OperationResult)
        assert result == OperationResult(0, "Dispense process executed successfully")

    def test_calls_set_output_pressure_with_calibration_pressure(self, dispenser):
        dispenser.dispense(self._DISPENSE_CMD)
        pressure_calls = [c.kwargs["pressure"] for c in dispenser.mock_pressure.set_output_pressure.call_args_list]
        assert 70 in pressure_calls

    def test_calls_set_output_pressure_with_zero_after_operation(self, dispenser):
        dispenser.dispense(self._DISPENSE_CMD)
        pressure_calls = [c.kwargs["pressure"] for c in dispenser.mock_pressure.set_output_pressure.call_args_list]
        assert 0 in pressure_calls

    def test_calls_select_valve_for_each_channel(self, dispenser):
        dispenser.dispense(self._DISPENSE_CMD)
        dispenser.mock_vaem.select_valve.assert_called_with(valve_id=1)

    def test_calls_set_valve_switching_time_for_each_channel(self, dispenser):
        dispenser.dispense(self._DISPENSE_CMD)
        dispenser.mock_vaem.set_valve_switching_time.assert_called()
        call_kwargs = dispenser.mock_vaem.set_valve_switching_time.call_args.kwargs
        assert call_kwargs["valve_id"] == 1

    def test_opening_time_is_int(self, dispenser):
        dispenser.dispense(self._DISPENSE_CMD)
        call_kwargs = dispenser.mock_vaem.set_valve_switching_time.call_args.kwargs
        assert isinstance(call_kwargs["opening_time"], int)

    def test_calls_open_selected_valves(self, dispenser):
        dispenser.dispense(self._DISPENSE_CMD)
        dispenser.mock_vaem.open_selected_valves.assert_called()

    def test_calls_deselect_valve_for_each_channel_after_operation(self, dispenser):
        dispenser.dispense(self._DISPENSE_CMD)
        dispenser.mock_vaem.deselect_valve.assert_any_call(1)

    def test_status_is_clear_after_success(self, dispenser):
        dispenser.dispense(self._DISPENSE_CMD)
        assert dispenser.fluid_control_status.code == 0

    def test_multi_channel_dispense_selects_all_channels(self, dispenser):
        cmd = {
            1: {"volume": 100, "liquid_class": "water"},
            2: {"volume": 150, "liquid_class": "water"},
        }
        dispenser.dispense(cmd)
        dispenser.mock_vaem.select_valve.assert_any_call(valve_id=1)
        dispenser.mock_vaem.select_valve.assert_any_call(valve_id=2)

    def test_multi_channel_deselects_all_channels(self, dispenser):
        cmd = {
            1: {"volume": 100, "liquid_class": "water"},
            2: {"volume": 150, "liquid_class": "water"},
        }
        dispenser.dispense(cmd)
        dispenser.mock_vaem.deselect_valve.assert_any_call(1)
        dispenser.mock_vaem.deselect_valve.assert_any_call(2)

    def test_get_status_called_on_valve_control_during_dispense(self, dispenser):
        initial_count = dispenser.mock_vaem.get_status.call_count
        dispenser.dispense(self._DISPENSE_CMD)
        assert dispenser.mock_vaem.get_status.call_count > initial_count

    def test_unknown_liquid_class_raises_value_error(self, dispenser):
        cmd = {1: {"volume": 100, "liquid_class": "lava"}}
        with pytest.raises(ValueError, match="not contained"):
            dispenser.dispense(cmd)

    def test_inactive_channel_raises_value_error(self, dispenser):
        cmd = {99: {"volume": 100, "liquid_class": "water"}}
        with pytest.raises(ValueError, match="active channel"):
            dispenser.dispense(cmd)

    def test_negative_volume_raises_value_error(self, dispenser):
        cmd = {1: {"volume": -1, "liquid_class": "water"}}
        with pytest.raises(ValueError, match="greater than or equal to zero"):
            dispenser.dispense(cmd)

    def test_opening_time_scales_with_volume(self, dispenser):
        """Larger volume must produce a larger opening time."""
        dispenser.dispense({1: {"volume": 50, "liquid_class": "water"}})
        time_50 = dispenser.mock_vaem.set_valve_switching_time.call_args.kwargs["opening_time"]

        dispenser.mock_vaem.reset_mock()

        dispenser.dispense({1: {"volume": 200, "liquid_class": "water"}})
        time_200 = dispenser.mock_vaem.set_valve_switching_time.call_args.kwargs["opening_time"]

        assert time_200 > time_50


# ---------------------------------------------------------------------------
# Aspirate (tested via Pipettor — Dispenser overrides aspirate to raise)
# ---------------------------------------------------------------------------


class TestAspirate:
    _ASPIRATE_CMD = {1: {"volume": 100, "liquid_class": "water"}}

    def test_calls_set_output_pressure_with_aspirate_pressure(self, pipettor_instance):
        pipettor_instance.aspirate(self._ASPIRATE_CMD)
        pressure_calls = [
            c.kwargs["pressure"] for c in pipettor_instance.mock_pressure.set_output_pressure.call_args_list
        ]
        assert -100 in pressure_calls

    def test_calls_select_valve_for_channel(self, pipettor_instance):
        pipettor_instance.aspirate(self._ASPIRATE_CMD)
        pipettor_instance.mock_vaem.select_valve.assert_called_with(valve_id=1)

    def test_calls_open_selected_valves(self, pipettor_instance):
        pipettor_instance.aspirate(self._ASPIRATE_CMD)
        pipettor_instance.mock_vaem.open_selected_valves.assert_called()

    def test_calls_deselect_valve_after_operation(self, pipettor_instance):
        pipettor_instance.aspirate(self._ASPIRATE_CMD)
        pipettor_instance.mock_vaem.deselect_valve.assert_any_call(1)

    def test_status_clear_after_success(self, pipettor_instance):
        pipettor_instance.aspirate(self._ASPIRATE_CMD)
        assert pipettor_instance.fluid_control_status.code == 0

    def test_aspirate_does_not_use_dispense_readiness_loop(self, pipettor_instance):
        """Aspirate path calls open_selected_valves exactly once (no retry loop)."""
        initial_count = pipettor_instance.mock_vaem.open_selected_valves.call_count
        pipettor_instance.aspirate(self._ASPIRATE_CMD)
        assert pipettor_instance.mock_vaem.open_selected_valves.call_count == initial_count + 1

    def test_returns_operation_result(self, pipettor_instance):
        result = pipettor_instance.aspirate(self._ASPIRATE_CMD)
        assert isinstance(result, OperationResult)
        assert result == OperationResult(0, "Aspirate process executed successfully")


# ---------------------------------------------------------------------------
# Mix
# ---------------------------------------------------------------------------


class TestMix:
    def test_dispenser_mix_raises_not_implemented(self, dispenser):
        """A dispenser is not composed with MixMixin; mix() rejects with NotImplementedError."""
        with pytest.raises(NotImplementedError):
            dispenser.mix({1: {"volume": 10.0, "liquid_class": "water"}}, 3)

    def test_succeeds_on_static_pipettor(self, pipettor_instance):
        """Mixing is valid on a static pipettor (no motion arm required)."""
        assert pipettor_instance.is_static is True
        pipettor_instance.mix({1: {"volume": 50, "liquid_class": "water"}}, cycles=2)
        # 2 cycles × (aspirate + dispense) → four valve selections
        assert pipettor_instance.mock_vaem.select_valve.call_count == 4

    def test_returns_operation_result(self, pipettor_instance):
        result = pipettor_instance.mix({1: {"volume": 50, "liquid_class": "water"}}, cycles=2)
        assert result == OperationResult(0, "Mix process executed successfully")


# ---------------------------------------------------------------------------
# get_status
# ---------------------------------------------------------------------------


class TestGetStatus:
    def test_returns_dict(self, dispenser):
        result = dispenser.get_status()
        assert isinstance(result, dict)

    def test_contains_exactly_three_keys(self, dispenser):
        result = dispenser.get_status()
        assert set(result.keys()) == {"pressure", "valve", "fluid_control_status"}

    def test_calls_get_status_word_on_pressure_control(self, dispenser):
        dispenser.get_status()
        dispenser.mock_pressure.get_status_word.assert_called()

    def test_calls_get_status_on_valve_control(self, dispenser):
        initial_count = dispenser.mock_vaem.get_status.call_count
        dispenser.get_status()
        assert dispenser.mock_vaem.get_status.call_count > initial_count

    def test_pgva_value_is_backend_return_value(self, dispenser):
        dispenser.mock_pressure.get_status_word.return_value = {"Status": "TestValue"}
        result = dispenser.get_status()
        assert result["pressure"] == {"Status": "TestValue"}

    def test_vaem_value_is_backend_return_value(self, dispenser):
        dispenser.mock_vaem.get_status.return_value = {"Readiness": 0, "TestKey": "TestVal"}
        result = dispenser.get_status()
        assert result["valve"]["TestKey"] == "TestVal"

    def test_pipettor_status_is_numeric_code(self, dispenser):
        result = dispenser.get_status()
        assert isinstance(result["fluid_control_status"], int)


# ---------------------------------------------------------------------------
# eject_tips / pickup_tips
# ---------------------------------------------------------------------------


class TestEjectTips:
    def test_dispenser_eject_tips_raises_not_implemented(self, dispenser):
        """A dispenser is not composed with TipHandlingMixin; eject_tips() rejects with NotImplementedError."""
        with pytest.raises(NotImplementedError):
            dispenser.eject_tips()

    def test_raises_not_implemented_when_static_on_pipettor(self, pipettor_instance):
        with pytest.raises(NotImplementedError, match="static"):
            pipettor_instance.eject_tips()

    def test_returns_success_tuple(self, pipettor_with_arm):
        result = pipettor_with_arm.eject_tips()
        assert result == OperationResult(0, "Tips ejected successfully")

    def test_status_clear_after_success(self, pipettor_with_arm):
        pipettor_with_arm.eject_tips()
        assert pipettor_with_arm.fluid_control_status.code == 0

    def test_pressurizes_to_449_mbar_each_cycle(self, pipettor_with_arm):
        pipettor_with_arm.eject_tips()
        pressures = _set_pressure_values(pipettor_with_arm.mock_pressure)
        assert pressures.count(449) == 3  # once per cycle

    def test_depressurizes_to_minus_449_mbar_each_cycle(self, pipettor_with_arm):
        pipettor_with_arm.eject_tips()
        pressures = _set_pressure_values(pipettor_with_arm.mock_pressure)
        assert pressures.count(-449) == 3  # once per cycle

    def test_resets_pressure_to_zero_after_all_cycles(self, pipettor_with_arm):
        pipettor_with_arm.eject_tips()
        pressures = _set_pressure_values(pipettor_with_arm.mock_pressure)
        assert pressures[-1] == 0

    def test_triggers_actuation_valve_twelve_times(self, pipettor_with_arm):
        # 3 cycles × 4 trigger calls (10, 1000, 10, 2000) = 12
        pipettor_with_arm.eject_tips()
        assert pipettor_with_arm.mock_pressure.trigger_actuation_valve.call_count == 12


class TestEjectCyclesFromConfig:
    @staticmethod
    def _pipettor(mocker, config):
        from conftest import _make_pressure_mock, _make_valve_mock

        from fluid_control import Pipettor

        mock_pressure, _state = _make_pressure_mock()
        mocker.patch("fluid_control.fluid_control.PGVA", return_value=mock_pressure)
        mocker.patch("fluid_control.fluid_control.VAEM", return_value=_make_valve_mock())
        mocker.patch("fluid_control.fluid_control.sleep")
        return Pipettor(config=config, mount_arm=MagicMock()), mock_pressure

    def test_one_configured_cycle_triggers_four_times(self, mocker, eight_channel_pipettor_config):
        eight_channel_pipettor_config["components"]["pipettor_1"]["eject"] = {"cycles": 1}
        pipettor, mock_pressure = self._pipettor(mocker, eight_channel_pipettor_config)

        result = pipettor.eject_tips()

        assert result.code == 0
        # 1 cycle × 4 trigger calls (10, 1000, 10, 2000), not 12
        assert mock_pressure.trigger_actuation_valve.call_count == 4
        pressures = _set_pressure_values(mock_pressure)
        assert pressures.count(449) == 1
        assert pressures.count(-449) == 1

    def test_zero_cycles_raises_before_any_actuation(self, mocker, eight_channel_pipettor_config):
        eight_channel_pipettor_config["components"]["pipettor_1"]["eject"] = {"cycles": 0}
        pipettor, mock_pressure = self._pipettor(mocker, eight_channel_pipettor_config)

        with pytest.raises(ValueError, match="eject.cycles"):
            pipettor.eject_tips()

        mock_pressure.trigger_actuation_valve.assert_not_called()
        pipettor.mount_arm.acknowledge_faults.assert_not_called()

    def test_zero_cycles_is_rejected_by_the_strict_schema(self, eight_channel_pipettor_config):
        from dataclasses import replace

        from configurator import STRICT, Configurator, Registry, ValidationError

        from fluid_control.configurator_adapter import pipettor_registration

        eight_channel_pipettor_config["components"]["pipettor_1"]["eject"] = {"cycles": 0}
        registration = replace(pipettor_registration(), builder=lambda view: object(), cleanup=None)

        with pytest.raises(ValidationError) as error:
            Configurator.bootstrap(
                eight_channel_pipettor_config, "pipettor_1", Registry([registration]), validation_mode=STRICT
            )

        assert error.value.code == "SCHEMA_VALIDATION_FAILED"


class TestPickupTips:
    def test_dispenser_pickup_tips_raises_not_implemented(self, dispenser):
        """A dispenser is not composed with TipHandlingMixin; pickup_tips() rejects with NotImplementedError."""
        with pytest.raises(NotImplementedError):
            dispenser.pickup_tips(0.5)

    def test_raises_not_implemented_when_static_on_pipettor(self, pipettor_instance):
        with pytest.raises(NotImplementedError, match="static"):
            pipettor_instance.pickup_tips(duration=0.5)

    def test_returns_success_tuple(self, pipettor_with_arm):
        result = pipettor_with_arm.pickup_tips(duration=0.5)
        assert result == OperationResult(0, "Tips picked up successfully")

    def test_status_clear_after_success(self, pipettor_with_arm):
        pipettor_with_arm.pickup_tips(duration=0.5)
        assert pipettor_with_arm.fluid_control_status.code == 0

    def test_jogs_arm_four_times_before_stall_exit(self, pipettor_with_arm):
        # TIP_RACK_POSITIONS = [0.0, 5.0, 10.0, 10.3, 10.5] mm
        # 2 large movements (no stall) + 2 small movements (stall count → 2 > 1 → exit)
        pipettor_with_arm.pickup_tips(duration=0.5)
        assert pipettor_with_arm.mock_arm.jog_task.call_count == 4

    def test_queries_position_five_times(self, pipettor_with_arm):
        # get_current_axis_position() called once before the loop + once per iteration (4)
        pipettor_with_arm.pickup_tips(duration=0.5)
        assert pipettor_with_arm.mock_arm.get_current_axis_position.call_count == 5

    def test_engages_after_descent_to_realistic_tip_rack_depth(self, pipettor_with_arm):
        # All 5 TIP_RACK_POSITIONS are consumed during pickup — one pre-loop
        # query plus one per jog iteration.  A further call raises StopIteration,
        # confirming the method traversed the full descent sequence.
        pipettor_with_arm.pickup_tips(duration=0.5)
        import pytest as _pytest

        with _pytest.raises(StopIteration):
            pipettor_with_arm.mock_arm.get_current_axis_position()

    def test_jog_called_with_downward_direction(self, pipettor_with_arm):
        pipettor_with_arm.pickup_tips(duration=0.5)
        for call in pipettor_with_arm.mock_arm.jog_task.call_args_list:
            # jog_task(True, False, duration=<seconds>) — first positional arg is forward/down
            assert call.args[0] is True

    def test_acknowledges_faults_on_arm(self, pipettor_with_arm):
        pipettor_with_arm.pickup_tips(duration=0.5)
        assert pipettor_with_arm.mock_arm.acknowledge_faults.called

    def test_enables_powerstage_during_jog_loop(self, pipettor_with_arm):
        pipettor_with_arm.pickup_tips(duration=0.5)
        assert pipettor_with_arm.mock_arm.enable_powerstage.called

    @pytest.mark.parametrize("duration", [0, 0.0, -0.5, float("nan"), float("inf")])
    def test_rejects_non_positive_or_non_finite_duration_before_jogging(self, pipettor_with_arm, duration):
        # edcon returns from jog_task(duration=0) at once with the jog still running: ZP would run to its limit.
        with pytest.raises(ValueError, match="duration"):
            pipettor_with_arm.pickup_tips(duration=duration)
        pipettor_with_arm.mock_arm.jog_task.assert_not_called()

    def test_stall_threshold_is_in_mm_not_drive_units(self, pipettor_with_arm):
        # The fixture's raw current_position() values are 1000x the mm values; compared against the
        # 0.5 "mm" threshold they never stall and the loop runs past the end of the rack sequence.
        result = pipettor_with_arm.pickup_tips(duration=0.5)
        assert result.code == 0
        pipettor_with_arm.mock_arm.current_position.assert_not_called()

    def test_stall_count_resets_when_the_arm_moves_again(self, pipettor_with_arm):
        # mm: 5.0 -> 5.2 (small, count 1) -> 10.0 (moves again, count back to 0)
        #     -> 10.3 (count 1) -> 10.5 (count 2, stalled). Without the reset it stops at 10.3 (4 jogs).
        pipettor_with_arm.mock_arm.get_current_axis_position.side_effect = [0.0, 5.0, 5.2, 10.0, 10.3, 10.5]
        result = pipettor_with_arm.pickup_tips(duration=0.5)
        assert result.code == 0
        assert pipettor_with_arm.mock_arm.jog_task.call_count == 5


# ---------------------------------------------------------------------------
# direct_command
# ---------------------------------------------------------------------------


class TestDirectCommand:
    def _set_vaem_ready(self, dispenser):
        """Override Readiness to 1 so the direct_command while-loop exits."""
        dispenser.mock_vaem.get_status.return_value = {
            "Status": 1,
            "Error": 0,
            "Readiness": 1,  # 1 = ready  →  direct_command while-loop exits
            "OperatingMode": 1,
            **{f"Valve{i}": 0 for i in range(1, 9)},
        }

    def test_calls_select_valve(self, dispenser):
        self._set_vaem_ready(dispenser)
        dispenser.direct_command({1: 100}, pressure=50)
        dispenser.mock_vaem.select_valve.assert_any_call(valve_id=1)

    def test_calls_set_valve_switching_time(self, dispenser):
        self._set_vaem_ready(dispenser)
        dispenser.direct_command({1: 100}, pressure=50)
        dispenser.mock_vaem.set_valve_switching_time.assert_any_call(valve_id=1, opening_time=100)

    def test_calls_open_selected_valves(self, dispenser):
        self._set_vaem_ready(dispenser)
        dispenser.direct_command({1: 100}, pressure=50)
        dispenser.mock_vaem.open_selected_valves.assert_called()

    def test_calls_set_output_pressure_with_requested_pressure(self, dispenser):
        self._set_vaem_ready(dispenser)
        dispenser.direct_command({1: 100}, pressure=50)
        pressure_calls = [c.kwargs["pressure"] for c in dispenser.mock_pressure.set_output_pressure.call_args_list]
        assert 50 in pressure_calls

    def test_returns_success_tuple_with_valid_inputs(self, dispenser):
        """
        ``direct_command`` with valid channel/pressure inputs returns status 0
        and the success message string.
        """
        self._set_vaem_ready(dispenser)
        result = dispenser.direct_command({1: 100}, pressure=50)
        assert result == OperationResult(0, "Direct command executed successfully")

    def test_deselects_all_channels_after_operation(self, dispenser):
        self._set_vaem_ready(dispenser)
        dispenser.direct_command({1: 100, 2: 200}, pressure=50)
        dispenser.mock_vaem.deselect_valve.assert_any_call(1)
        dispenser.mock_vaem.deselect_valve.assert_any_call(2)

    def test_sets_pressure_to_negative_one_after_valves_open(self, dispenser):
        self._set_vaem_ready(dispenser)
        dispenser.direct_command({1: 100}, pressure=50)
        pressure_calls = [c.kwargs["pressure"] for c in dispenser.mock_pressure.set_output_pressure.call_args_list]
        assert -1 in pressure_calls

    def test_invalid_channel_returns_error_tuple(self, dispenser):
        self._set_vaem_ready(dispenser)
        result = dispenser.direct_command({99: 100}, pressure=50)
        assert result[0] == 1
        assert isinstance(result[1], str)

    def test_invalid_opening_time_returns_error_tuple(self, dispenser):
        self._set_vaem_ready(dispenser)
        result = dispenser.direct_command({1: 0}, pressure=50)
        assert result[0] == 1
        assert isinstance(result[1], str)


# ---------------------------------------------------------------------------
# PressureOverLiquidControl dunder methods / protocols
# ---------------------------------------------------------------------------


class TestPressureOverLiquidControlRepr:
    def test_repr_is_string(self, dispenser):
        assert isinstance(repr(dispenser), str)

    def test_repr_contains_class_name(self, dispenser):
        assert "Dispenser" in repr(dispenser)

        assert "dispenser" in repr(dispenser)


class TestPressureOverLiquidControlLen:
    def test_len_equals_channel_count(self, dispenser):
        assert len(dispenser) == dispenser.channel_count

    def test_len_dispenser_is_two(self, dispenser):
        assert len(dispenser) == 2

    def test_len_pipettor_is_eight(self, pipettor_instance):
        assert len(pipettor_instance) == 8


class TestPressureOverLiquidControlIter:
    def test_iter_yields_active_channels(self, dispenser):
        assert list(dispenser) == dispenser.active_channels

    def test_iter_count_matches_active_valve_count(self, dispenser):
        assert len(list(dispenser)) == dispenser.active_valve_count

    def test_iter_pipettor_yields_all_eight_channels(self, pipettor_instance):
        assert list(pipettor_instance) == list(range(1, 9))


class TestPressureOverLiquidControlContains:
    def test_active_channel_is_contained(self, dispenser):
        for ch in dispenser.active_channels:
            assert ch in dispenser

    def test_inactive_channel_not_contained(self, dispenser):
        assert 99 not in dispenser

    def test_zero_not_contained(self, dispenser):
        assert 0 not in dispenser


class TestPressureOverLiquidControlEquality:
    def test_equal_to_itself(self, dispenser):
        assert dispenser == dispenser

    def test_not_equal_to_different_component_type(self, dispenser, pipettor_instance):
        assert dispenser != pipettor_instance

    def test_returns_not_implemented_for_non_fluid_control(self, dispenser):
        result = dispenser.__eq__("not-a-fluid-control")
        assert result is NotImplemented


class TestPressureOverLiquidControlHash:
    def test_hash_returns_int(self, dispenser):
        assert isinstance(hash(dispenser), int)

    def test_usable_as_dict_key(self, dispenser):
        d = {dispenser: "value"}
        assert d[dispenser] == "value"

    def test_same_config_same_hash(self, mocker, dispenser_config):
        # Build two independent instances from identical config
        from unittest.mock import MagicMock
        from fluid_control import Dispenser

        def _make_instances():
            state = {"pressure": 0}
            mock_pressure = MagicMock()
            mock_pressure.set_output_pressure.side_effect = lambda pressure: state.update({"pressure": pressure})
            mock_pressure.get_output_pressure.side_effect = lambda: state["pressure"]
            mock_vaem = MagicMock()
            mock_vaem.get_status.return_value = {"Readiness": 0, **{f"Valve{i}": 0 for i in range(1, 9)}}
            mocker.patch("fluid_control.fluid_control.PGVA", return_value=mock_pressure)
            mocker.patch("fluid_control.fluid_control.VAEM", return_value=mock_vaem)
            mocker.patch("fluid_control.fluid_control.sleep")
            return Dispenser(config=dispenser_config)

        d1 = _make_instances()
        d2 = _make_instances()
        assert hash(d1) == hash(d2)


class TestPressureOverLiquidControlContextManager:
    def test_enter_returns_self(self, dispenser):
        result = dispenser.__enter__()
        assert result is dispenser

    def test_context_manager_enter_returns_self(self, dispenser):
        with dispenser as d:
            assert d is dispenser

    def test_exit_sets_pressure_to_zero(self, dispenser):
        with dispenser:
            pass
        pressure_calls = _set_pressure_values(dispenser.mock_pressure)
        assert pressure_calls[-1] == 0

    def test_exit_deselects_all_channels(self, dispenser):
        with dispenser:
            pass
        for ch in range(1, dispenser.channel_count + 1):
            dispenser.mock_vaem.deselect_valve.assert_any_call(valve_id=ch)

    def test_exit_clears_status(self, dispenser):
        dispenser.fluid_control_status.set_error()
        with dispenser:
            pass
        assert dispenser.fluid_control_status.code == 0

    def test_exit_returns_false(self, dispenser):
        result = dispenser.__exit__(None, None, None)
        assert result is False

    def test_exit_does_not_suppress_exceptions(self, dispenser):
        with pytest.raises(ValueError):
            with dispenser:
                raise ValueError("test error")

    def test_close_is_idempotent_for_owned_connections(self, mocker, dispenser_config):
        pressure, valve, pressure_client, valve_close = _controller_pair()
        mocker.patch("fluid_control.fluid_control.PGVA", return_value=pressure)
        mocker.patch("fluid_control.fluid_control.VAEM", return_value=valve)
        mocker.patch("fluid_control.fluid_control.sleep")

        from fluid_control import Dispenser

        instance = Dispenser(config=dispenser_config)
        instance.close()
        instance.close()

        pressure_client.close.assert_called_once_with()
        valve_close.assert_called_once_with()

    def test_context_exit_uses_close_once(self, mocker, dispenser_config):
        pressure, valve, pressure_client, valve_close = _controller_pair()
        mocker.patch("fluid_control.fluid_control.PGVA", return_value=pressure)
        mocker.patch("fluid_control.fluid_control.VAEM", return_value=valve)
        mocker.patch("fluid_control.fluid_control.sleep")

        from fluid_control import Dispenser

        instance = Dispenser(config=dispenser_config)
        with instance:
            pass
        instance.close()

        pressure_client.close.assert_called_once_with()
        valve_close.assert_called_once_with()

    def test_injected_controllers_remain_caller_owned(self, dispenser_config):
        pressure, valve, pressure_client, valve_close = _controller_pair()
        from fluid_control import Dispenser

        instance = Dispenser(config=dispenser_config, pressure_control=pressure, valve_control=valve)
        instance.close()

        pressure_client.close.assert_not_called()
        valve_close.assert_not_called()

    def test_partial_construction_closes_pressure_and_preserves_valve_error(self, mocker, dispenser_config):
        pressure, _valve, pressure_client, _valve_close = _controller_pair()
        original_error = RuntimeError("valve initialization failed")
        mocker.patch("fluid_control.fluid_control.PGVA", return_value=pressure)
        mocker.patch("fluid_control.fluid_control.VAEM", side_effect=original_error)

        from fluid_control import Dispenser

        with pytest.raises(BuilderError) as caught:
            Dispenser(config=dispenser_config)

        assert caught.value.cause is original_error
        pressure_client.close.assert_called_once_with()


class TestWaitValveControlReady:
    def test_exits_when_readiness_is_truthy(self, dispenser):
        """_wait_valve_control_ready polls get_status until Readiness is truthy."""
        dispenser.mock_vaem.get_status.return_value = {
            "Status": 1,
            "Error": 0,
            "Readiness": 1,
            "OperatingMode": 1,
            **{f"Valve{i}": 0 for i in range(1, 9)},
        }
        dispenser._wait_valve_control_ready()  # must not block
        dispenser.mock_vaem.get_status.assert_called()

    def test_polls_get_status_at_least_once(self, dispenser):
        dispenser.mock_vaem.get_status.return_value = {
            "Status": 1,
            "Error": 0,
            "Readiness": 1,
            "OperatingMode": 1,
            **{f"Valve{i}": 0 for i in range(1, 9)},
        }
        initial = dispenser.mock_vaem.get_status.call_count
        dispenser._wait_valve_control_ready()
        assert dispenser.mock_vaem.get_status.call_count > initial


class TestWaitTimeouts:
    """The polling loops must be bounded so a stuck sensor cannot hang forever."""

    def test_wait_output_pressure_raises_timeout_when_never_converges(self, dispenser):
        # Pressure reading never approaches the target → loop must time out.
        dispenser.mock_pressure.get_output_pressure.side_effect = None
        dispenser.mock_pressure.get_output_pressure.return_value = 9999
        with pytest.raises(TimeoutError):
            dispenser._wait_output_pressure(0, timeout=0.01)

    def test_wait_valve_control_ready_raises_timeout_when_never_ready(self, dispenser):
        dispenser.mock_vaem.get_status.return_value = {
            "Status": 1,
            "Error": 0,
            "Readiness": 0,  # never becomes ready
            "OperatingMode": 1,
            **{f"Valve{i}": 0 for i in range(1, 9)},
        }
        with pytest.raises(TimeoutError):
            dispenser._wait_valve_control_ready(timeout=0.01)

    def test_direct_command_returns_error_on_valve_readiness_timeout(self, dispenser, monkeypatch):
        # Valve never reports Readiness==1; the bounded loop must raise, and
        # direct_command converts that into an error result tuple.
        monkeypatch.setattr("fluid_control.fluid_control._DEFAULT_WAIT_TIMEOUT_S", 0.01)
        dispenser.mock_vaem.get_status.return_value = {
            "Status": 1,
            "Error": 0,
            "Readiness": 0,
            "OperatingMode": 1,
            **{f"Valve{i}": 0 for i in range(1, 9)},
        }
        result = dispenser.direct_command({1: 100}, pressure=50)
        assert result[0] == 1
        assert "Timed out" in result[1]


class TestCapabilityDefaults:
    """A device raises NotImplementedError for capabilities it does not compose."""

    def test_dispenser_aspirate_raises_not_implemented(self, dispenser):
        with pytest.raises(NotImplementedError):
            dispenser.aspirate({1: {"volume": 10.0, "liquid_class": "water"}})

    def test_dispenser_mix_raises_not_implemented(self, dispenser):
        with pytest.raises(NotImplementedError):
            dispenser.mix({1: {"volume": 10.0, "liquid_class": "water"}}, 3)

    def test_dispenser_pickup_tips_raises_not_implemented(self, dispenser):
        with pytest.raises(NotImplementedError):
            dispenser.pickup_tips(0.5)

    def test_dispenser_eject_tips_raises_not_implemented(self, dispenser):
        with pytest.raises(NotImplementedError):
            dispenser.eject_tips()

    def test_error_message_names_the_device_type(self, dispenser):
        with pytest.raises(NotImplementedError, match="Dispenser"):
            dispenser.aspirate({1: {"volume": 10.0, "liquid_class": "water"}})


class TestRequireArm:
    """_require_arm returns the configured axis or raises for a static instance."""

    def test_returns_configured_arm(self, pipettor_with_arm):
        assert pipettor_with_arm._require_arm() is pipettor_with_arm.mount_arm

    def test_static_instance_raises_not_implemented(self, dispenser):
        assert dispenser.mount_arm is None
        with pytest.raises(NotImplementedError):
            dispenser._require_arm()


class TestOperationResult:
    """OperationResult is both index- and attribute-accessible and behaves as a tuple."""

    @staticmethod
    def _set_vaem_ready(dispenser):
        dispenser.mock_vaem.get_status.return_value = {
            "Status": 1,
            "Error": 0,
            "Readiness": 1,
            "OperatingMode": 1,
            **{f"Valve{i}": 0 for i in range(1, 9)},
        }

    def test_direct_command_returns_operation_result(self, dispenser):
        self._set_vaem_ready(dispenser)
        result = dispenser.direct_command({1: 100}, pressure=50)
        assert isinstance(result, OperationResult)

    def test_supports_index_and_attribute_access(self, dispenser):
        self._set_vaem_ready(dispenser)
        result = dispenser.direct_command({1: 100}, pressure=50)
        assert result[0] == result.code == 0
        assert result[1] == result.message

    def test_is_a_tuple(self, dispenser):
        self._set_vaem_ready(dispenser)
        result = dispenser.direct_command({1: 100}, pressure=50)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_construction_dual_access(self):
        result = OperationResult(0, "done")
        assert result[0] == 0
        assert result[1] == "done"
        assert result.code == 0
        assert result.message == "done"
        assert result == (0, "done")

    def test_error_path_returns_operation_result(self, dispenser, monkeypatch):
        monkeypatch.setattr("fluid_control.fluid_control._DEFAULT_WAIT_TIMEOUT_S", 0.01)
        dispenser.mock_vaem.get_status.return_value = {
            "Status": 1,
            "Error": 0,
            "Readiness": 0,
            "OperatingMode": 1,
            **{f"Valve{i}": 0 for i in range(1, 9)},
        }
        result = dispenser.direct_command({1: 100}, pressure=50)
        assert isinstance(result, OperationResult)
        assert result.code == 1


# ---------------------------------------------------------------------------
# Validation happens before any valve or pressure I/O
# ---------------------------------------------------------------------------


class TestValidateBeforeIO:
    def test_aspirate_with_bad_later_channel_touches_no_valve(self, pipettor_instance):
        pipettor_instance.mock_vaem.reset_mock()
        with pytest.raises(ValueError):
            pipettor_instance.aspirate(
                {1: {"volume": 10, "liquid_class": "water"}, 9: {"volume": 10, "liquid_class": "water"}}
            )
        pipettor_instance.mock_vaem.select_valve.assert_not_called()
        pipettor_instance.mock_vaem.set_valve_switching_time.assert_not_called()

    def test_dispense_with_bad_later_liquid_class_touches_no_valve(self, dispenser):
        dispenser.mock_vaem.reset_mock()
        with pytest.raises(ValueError):
            dispenser.dispense({1: {"volume": 10, "liquid_class": "water"}, 2: {"volume": 10, "liquid_class": "oil"}})
        dispenser.mock_vaem.select_valve.assert_not_called()

    def test_direct_command_with_bad_later_time_touches_no_valve_or_pressure(self, dispenser):
        dispenser.mock_vaem.reset_mock()
        dispenser.mock_pressure.set_output_pressure.reset_mock()
        result = dispenser.direct_command({1: 100, 2: 0}, pressure=50)
        assert result.code == 1
        dispenser.mock_vaem.select_valve.assert_not_called()
        dispenser.mock_pressure.set_output_pressure.assert_not_called()


# ---------------------------------------------------------------------------
# Zero-volume and non-positive opening times (channels that must not fire)
# ---------------------------------------------------------------------------


def _reject_negative_times(valve_id: int, opening_time: int) -> None:
    """Mimic the VAEM driver, which raises ValueError for a negative opening time."""
    if opening_time < 0:
        raise ValueError(f"opening_time {opening_time} out of range")


class TestZeroVolumeChannelsAreSkipped:
    def test_zero_volume_channel_with_negative_intercept_is_not_selected(self, pipettor_instance):
        # Fixture aspirate model, channel 2 at 0 uL: int(1.338858492 * 0 - 10.60199499) = -10 ms,
        # which the real VAEM driver rejects mid-operation. Channel 1 at 50 uL: int(66.44 - 10.50) = 55 ms.
        vaem = pipettor_instance.mock_vaem
        vaem.set_valve_switching_time.side_effect = _reject_negative_times
        vaem.reset_mock()

        pipettor_instance.aspirate(
            {1: {"volume": 50, "liquid_class": "water"}, 2: {"volume": 0, "liquid_class": "water"}}
        )

        assert pipettor_instance.fluid_control_status.code == 0
        vaem.select_valve.assert_called_once_with(valve_id=1)
        vaem.set_valve_switching_time.assert_called_once_with(valve_id=1, opening_time=55)

    def test_zero_volume_channel_with_positive_intercept_does_not_fire(self, pipettor_instance):
        # A positive intercept (e.g. +28 ms on valve 2 of a booked model) would open the valve for
        # 28 ms at 0 uL: a phantom draw.
        calibration = pipettor_instance.config["calibration"]
        calibration["water"]["aspirate"]["volume_offset_coefficients"]["2"]["volume_offset"] = 28.0
        pipettor_instance.set_new_calibration(calibration)
        vaem = pipettor_instance.mock_vaem
        vaem.reset_mock()

        pipettor_instance.aspirate(
            {1: {"volume": 50, "liquid_class": "water"}, 2: {"volume": 0, "liquid_class": "water"}}
        )

        selected = [c.kwargs["valve_id"] for c in vaem.select_valve.call_args_list]
        assert selected == [1]
        assert all(c.kwargs["valve_id"] != 2 for c in vaem.set_valve_switching_time.call_args_list)
        vaem.deselect_valve.assert_any_call(valve_id=2)

    def test_all_zero_volumes_fire_nothing(self, dispenser):
        dispenser.mock_vaem.set_valve_switching_time.side_effect = _reject_negative_times
        dispenser.mock_vaem.reset_mock()
        dispenser.mock_pressure.set_output_pressure.reset_mock()

        dispenser.dispense({1: {"volume": 0, "liquid_class": "water"}, 2: {"volume": 0, "liquid_class": "water"}})

        assert dispenser.fluid_control_status.code == 0
        dispenser.mock_vaem.open_selected_valves.assert_not_called()
        dispenser.mock_vaem.select_valve.assert_not_called()
        dispenser.mock_pressure.set_output_pressure.assert_not_called()


# ---------------------------------------------------------------------------
# Timing model channel count: n = channels fired in the command
# ---------------------------------------------------------------------------


class TestTimingUsesFiringChannelCount:
    """The fixture's dispense model depends on n: t = (0.826181241 + 0.01*ch)*V + 0.321305707*n - 4.857648804 - 0.1*ch."""

    def _times(self, pipettor) -> dict[int, int]:
        return {
            c.kwargs["valve_id"]: c.kwargs["opening_time"]
            for c in pipettor.mock_vaem.set_valve_switching_time.call_args_list
        }

    def test_two_channel_dispense_uses_n_equals_two(self, pipettor_instance):
        # 8-channel pipettor, 100 uL on channels 1 and 2:
        #   n = 2: ch1 int(79.303) = 79 ms, ch2 int(80.203) = 80 ms
        #   n = 8: ch1 int(81.231) = 81 ms, ch2 int(82.131) = 82 ms   (what every shot used before)
        pipettor_instance.mock_vaem.reset_mock()
        pipettor_instance.dispense(
            {1: {"volume": 100, "liquid_class": "water"}, 2: {"volume": 100, "liquid_class": "water"}}
        )
        assert self._times(pipettor_instance) == {1: 79, 2: 80}

    def test_single_channel_dispense_uses_n_equals_one(self, pipettor_instance):
        # n = 1: ch1 int(78.982) = 78 ms (n = 8 would give 81 ms)
        pipettor_instance.mock_vaem.reset_mock()
        pipettor_instance.dispense({1: {"volume": 100, "liquid_class": "water"}})
        assert self._times(pipettor_instance) == {1: 78}

    def test_zero_volume_channels_are_not_counted(self, pipettor_instance):
        # channel 2 at 0 uL does not fire, so channel 1 is timed at n = 1: int(78.982) = 78 ms
        pipettor_instance.mock_vaem.reset_mock()
        pipettor_instance.dispense(
            {1: {"volume": 100, "liquid_class": "water"}, 2: {"volume": 0, "liquid_class": "water"}}
        )
        assert self._times(pipettor_instance) == {1: 78}

    def test_full_column_dispense_still_uses_n_equals_eight(self, pipettor_instance):
        pipettor_instance.mock_vaem.reset_mock()
        pipettor_instance.dispense({ch: {"volume": 100, "liquid_class": "water"} for ch in range(1, 9)})
        times = self._times(pipettor_instance)
        assert times[1] == 81
        assert times[2] == 82


# ---------------------------------------------------------------------------
# Cleanup after a failed operation
# ---------------------------------------------------------------------------


class TestCleanupAfterFailure:
    @staticmethod
    def _fail_on_second_channel(instance):
        def _set_time(valve_id, opening_time):
            if valve_id == 2:
                raise RuntimeError("VAEM write failed")

        instance.mock_vaem.set_valve_switching_time.side_effect = _set_time
        instance.mock_vaem.reset_mock()
        instance.mock_pressure.set_output_pressure.reset_mock()

    def test_failed_aspirate_deselects_selected_valves_and_sets_neutral(self, pipettor_instance):
        self._fail_on_second_channel(pipettor_instance)
        with pytest.raises(RuntimeError, match="VAEM write failed"):
            pipettor_instance.aspirate(
                {1: {"volume": 50, "liquid_class": "water"}, 2: {"volume": 50, "liquid_class": "water"}}
            )

        pipettor_instance.mock_vaem.select_valve.assert_any_call(valve_id=1)
        pipettor_instance.mock_vaem.deselect_valve.assert_any_call(1)
        pipettor_instance.mock_vaem.open_selected_valves.assert_not_called()
        assert _set_pressure_values(pipettor_instance.mock_pressure)[-1] == 0

    def test_failed_direct_command_deselects_selected_valves_and_sets_neutral(self, dispenser):
        self._fail_on_second_channel(dispenser)
        result = dispenser.direct_command({1: 100, 2: 100}, pressure=50)

        assert result.code == 1
        dispenser.mock_vaem.deselect_valve.assert_any_call(1)
        dispenser.mock_vaem.open_selected_valves.assert_not_called()
        assert _set_pressure_values(dispenser.mock_pressure)[-1] == -1

    def test_cleanup_failure_does_not_hide_the_original_error(self, pipettor_instance):
        self._fail_on_second_channel(pipettor_instance)
        pipettor_instance.mock_vaem.deselect_valve.side_effect = OSError("link down")
        with pytest.raises(RuntimeError, match="VAEM write failed"):
            pipettor_instance.aspirate(
                {1: {"volume": 50, "liquid_class": "water"}, 2: {"volume": 50, "liquid_class": "water"}}
            )


# ---------------------------------------------------------------------------
# Pressure changes wait for the VAEM to finish the valve cycle
# ---------------------------------------------------------------------------


class TestPressureWaitsForValveCycle:
    @staticmethod
    def _record(instance, mocker, readiness_after_open: list[int]) -> list[tuple]:
        """Log open / status / pressure / sleep events; status reads after the open follow ``readiness_after_open``."""
        import fluid_control.fluid_control as fc

        events: list[tuple] = []
        vaem, pressure = instance.mock_vaem, instance.mock_pressure
        pending = list(readiness_after_open)
        set_pressure = pressure.set_output_pressure.side_effect

        def _open():
            events.append(("open",))
            pending[:] = list(readiness_after_open)

        def _status():
            readiness = pending.pop(0) if pending else 1
            events.append(("status", readiness))
            return {"Status": 1, "Error": 0, "Readiness": readiness, "OperatingMode": 1}

        def _set(pressure):
            events.append(("pressure", pressure))
            set_pressure(pressure=pressure)

        vaem.open_selected_valves.side_effect = _open
        vaem.get_status.side_effect = _status
        pressure.set_output_pressure.side_effect = _set
        mocker.patch.object(fc, "sleep", side_effect=lambda s: events.append(("sleep", s)))
        return events

    def test_aspirate_sets_neutral_pressure_only_after_readiness_is_one(self, pipettor_instance, mocker):
        # VAEM still busy for three reads after the host has slept the longest valve time.
        events = self._record(pipettor_instance, mocker, readiness_after_open=[0, 0, 0, 0, 1])
        pipettor_instance.aspirate({1: {"volume": 100, "liquid_class": "water"}})

        neutral = events.index(("pressure", 0))
        assert ("status", 1) in events[:neutral]
        last_status_before_neutral = [e for e in events[:neutral] if e[0] == "status"][-1]
        assert last_status_before_neutral == ("status", 1)

    def test_dispense_sets_neutral_pressure_only_after_readiness_is_one(self, pipettor_instance, mocker):
        events = self._record(pipettor_instance, mocker, readiness_after_open=[0, 0, 0, 1])
        pipettor_instance.dispense({1: {"volume": 100, "liquid_class": "water"}})

        neutral = events.index(("pressure", 0))
        last_status_before_neutral = [e for e in events[:neutral] if e[0] == "status"][-1]
        assert last_status_before_neutral == ("status", 1)
        # the dispense open loop itself is unchanged: one open, stopped by the first busy read
        assert events.count(("open",)) == 1

    def test_direct_command_sleeps_longest_time_before_polling_readiness(self, dispenser, mocker):
        events = self._record(dispenser, mocker, readiness_after_open=[1])
        result = dispenser.direct_command({1: 100, 2: 250}, pressure=50)

        assert result.code == 0
        opened = events.index(("open",))
        assert events[opened + 1] == ("sleep", 0.25)
        assert events.index(("pressure", -1)) > opened + 1


# ---------------------------------------------------------------------------
# Hardware lock: concurrent callers do not interleave controller traffic
# ---------------------------------------------------------------------------


class TestHardwareLock:
    @staticmethod
    def _record_threads(instance) -> list[str]:
        """Record the calling thread of every controller call.

        The first ``select_valve`` call waits (up to 0.5 s) for a second thread to reach the
        hardware, so without a lock the two call sequences reliably interleave.
        """
        import threading
        from unittest import mock

        events: list[str] = []
        second_caller = threading.Event()

        def recorder(orig, pause_first_caller=False):
            def _side_effect(*args, **kwargs):
                name = threading.current_thread().name
                events.append(name)
                if name != events[0]:
                    second_caller.set()
                elif pause_first_caller:
                    second_caller.wait(timeout=0.5)
                return orig(*args, **kwargs) if orig is not None else mock.DEFAULT

            return _side_effect

        vaem, pressure = instance.mock_vaem, instance.mock_pressure
        for name in ("select_valve", "set_valve_switching_time", "open_selected_valves", "get_status", "deselect_valve"):
            m = getattr(vaem, name)
            m.side_effect = recorder(m.side_effect, pause_first_caller=(name == "select_valve"))
        for name in ("set_output_pressure", "get_output_pressure"):
            m = getattr(pressure, name)
            m.side_effect = recorder(m.side_effect)
        return events

    def test_two_threads_calling_direct_command_do_not_interleave(self, dispenser):
        import threading

        dispenser.mock_vaem.get_status.return_value = {"Status": 1, "Error": 0, "Readiness": 1, "OperatingMode": 1}
        events = self._record_threads(dispenser)
        results = {}

        def run(channel):
            results[threading.current_thread().name] = dispenser.direct_command({channel: 100}, pressure=50)

        first = threading.Thread(target=run, args=(1,), name="A")
        second = threading.Thread(target=run, args=(2,), name="B")
        first.start()
        while not events:  # A is inside direct_command before B starts
            pass
        second.start()
        first.join(timeout=10)
        second.join(timeout=10)

        assert results["A"].code == 0
        assert results["B"].code == 0
        # one contiguous block of calls per thread: the thread name changes exactly once
        switches = sum(1 for a, b in zip(events, events[1:], strict=False) if a != b)
        assert switches == 1, events

    def test_lock_is_reentrant_for_mix(self, pipettor_instance):
        # mix holds the lock and calls _handle_liquid, which takes it again
        pipettor_instance.mix({1: {"volume": 50, "liquid_class": "water"}}, cycles=1)
        assert pipettor_instance.fluid_control_status.code == 0


# ---------------------------------------------------------------------------
# direct_command(fast_return=True): neutral + deselect in the background
# ---------------------------------------------------------------------------


class TestDirectCommandFastReturn:
    @staticmethod
    def _gate_neutral_write(dispenser):
        """Block the -1 mbar (neutral) write until the returned Event is set."""
        import threading

        gate = threading.Event()
        set_pressure = dispenser.mock_pressure.set_output_pressure.side_effect

        def _set(pressure):
            if pressure == -1:
                assert gate.wait(timeout=5), "neutral write never released"
            set_pressure(pressure=pressure)

        dispenser.mock_pressure.set_output_pressure.side_effect = _set
        dispenser.mock_vaem.get_status.return_value = {"Status": 1, "Error": 0, "Readiness": 1, "OperatingMode": 1}
        dispenser.mock_vaem.reset_mock()
        return gate

    def test_returns_before_deselect_and_next_call_waits_for_it(self, dispenser):
        import threading

        gate = self._gate_neutral_write(dispenser)
        vaem = dispenser.mock_vaem

        result = dispenser.direct_command({1: 100}, pressure=50, fast_return=True)

        assert result == OperationResult(0, "Direct command executed successfully")
        vaem.deselect_valve.assert_not_called()  # cleanup still blocked on the neutral write

        second = threading.Thread(target=dispenser.direct_command, args=({2: 100}, 50))
        second.start()
        second.join(timeout=0.3)
        assert second.is_alive()  # waiting for the first call's cleanup
        assert vaem.select_valve.call_args_list == [((), {"valve_id": 1})]

        gate.set()
        second.join(timeout=5)
        assert not second.is_alive()
        names = [c[0] for c in vaem.mock_calls]
        calls = vaem.mock_calls
        first_deselect = next(i for i, c in enumerate(calls) if c == ("deselect_valve", (1,), {}))
        second_select = next(i for i, c in enumerate(calls) if c == ("select_valve", (), {"valve_id": 2}))
        assert first_deselect < second_select, names

    def test_fast_return_writes_neutral_without_waiting_for_it(self, dispenser):
        gate = self._gate_neutral_write(dispenser)
        gate.set()
        dispenser.mock_pressure.get_output_pressure.reset_mock()

        dispenser.direct_command({1: 100}, pressure=50, fast_return=True)
        dispenser.get_status()  # joins the cleanup

        dispenser.mock_vaem.deselect_valve.assert_called_once_with(1)
        assert _set_pressure_values(dispenser.mock_pressure)[-1] == -1
        # only the pre-shot wait polled the pressure; nothing waited for -1 mbar
        assert dispenser.mock_pressure.get_output_pressure.call_count == 1

    def test_failed_cleanup_is_retried_by_the_next_call(self, dispenser):
        gate = self._gate_neutral_write(dispenser)
        gate.set()
        failures = iter([RuntimeError("modbus down")])

        def _deselect(channel, *args, **kwargs):
            err = next(failures, None)
            if err is not None:
                raise err

        dispenser.mock_vaem.deselect_valve.side_effect = _deselect

        dispenser.direct_command({1: 100}, pressure=50, fast_return=True)
        dispenser.get_status()

        assert dispenser.mock_vaem.deselect_valve.call_count == 2  # failed once in the thread, retried


# ---------------------------------------------------------------------------
# direct_command settle_s: hold the pressure before opening
# ---------------------------------------------------------------------------


class TestDirectCommandSettle:
    @staticmethod
    def _record(dispenser, mocker) -> list[tuple]:
        import fluid_control.fluid_control as fc

        events: list[tuple] = []
        set_pressure = dispenser.mock_pressure.set_output_pressure.side_effect

        def _set(pressure):
            events.append(("pressure", pressure))
            set_pressure(pressure=pressure)

        dispenser.mock_pressure.set_output_pressure.side_effect = _set
        dispenser.mock_vaem.open_selected_valves.side_effect = lambda: events.append(("open",))
        dispenser.mock_vaem.get_status.return_value = {"Status": 1, "Error": 0, "Readiness": 1, "OperatingMode": 1}
        mocker.patch.object(fc, "sleep", side_effect=lambda s: events.append(("sleep", s)))
        return events

    def test_settles_between_pressure_wait_and_open(self, dispenser, mocker):
        events = self._record(dispenser, mocker)
        result = dispenser.direct_command({1: 100}, pressure=50, settle_s=0.1)

        assert result.code == 0
        opened = events.index(("open",))
        assert events[opened - 1] == ("sleep", 0.1)
        assert events.index(("pressure", 50)) < opened - 1

    def test_default_does_not_settle(self, dispenser, mocker):
        events = self._record(dispenser, mocker)
        dispenser.direct_command({1: 100}, pressure=50)
        opened = events.index(("open",))
        assert events[opened - 1][0] != "sleep"

    @pytest.mark.parametrize("settle_s", [-0.1, float("nan")])
    def test_rejects_invalid_settle_before_any_io(self, dispenser, settle_s):
        dispenser.mock_pressure.set_output_pressure.reset_mock()
        result = dispenser.direct_command({1: 100}, pressure=50, settle_s=settle_s)
        assert result.code == 1
        dispenser.mock_pressure.set_output_pressure.assert_not_called()
