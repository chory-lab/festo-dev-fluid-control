# SPDX-FileCopyrightText: 2026 Festo SE & Co. KG

"""
Fluid control abstractions and the PressureOverLiquidControl implementation.

Provides the base class hierarchy for all pipettor and dispenser fluid-handling
operations, including pressure management, valve timing, tip pickup, and ejection.
"""

from abc import ABC
from collections.abc import Callable, Iterable, Iterator, KeysView
from enum import IntEnum
from time import monotonic, sleep
from typing import Any, Concatenate, NamedTuple, ParamSpec, TypedDict, TypeVar
import functools
import json
import threading
import math
import logging
from pathlib import Path
from pgva import PGVA, PGVATCPConfig
from vaem import VAEM, VAEMTCPConfig
from applied_motion import Axis
from configurator import RuntimeRegistry

# Library modules must not configure the root logger or open log files on import;
# that is the responsibility of the application entry point. Attach a NullHandler so
# log records are silently dropped unless the application configures logging.
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _close_failed_runtime(runtime: RuntimeRegistry, owns_runtime: bool) -> None:
    """Close a constructor-owned runtime after component resolution fails."""
    if not owns_runtime:
        return
    try:
        runtime.close()
    except Exception:
        logger.warning("Failed to close fluid-control runtime after constructor failure", exc_info=True)


# Bounds for the hardware-readiness/pressure polling loops so a stuck sensor or
# controller cannot hang the process indefinitely.
_DEFAULT_WAIT_TIMEOUT_S = 30.0
_WAIT_POLL_INTERVAL_S = 0.05
# Neutral pressure written after a direct_command, and how long the next call waits for a
# fast-return cleanup (the PGVA driver can itself block for up to 30 s on a pressure write).
_DIRECT_COMMAND_NEUTRAL_MBAR = -1
_CLEANUP_JOIN_TIMEOUT_S = 2 * _DEFAULT_WAIT_TIMEOUT_S


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _hardware_locked(method: Callable[Concatenate[Any, _P], _R]) -> Callable[Concatenate[Any, _P], _R]:
    """Run a method while holding the instance's re-entrant hardware lock.

    Every entry point that talks to the pressure or valve controller (or the mount
    arm) takes this lock, so calls from several threads (e.g. a gRPC worker pool)
    run one after another instead of interleaving their Modbus sequences. Inside
    the lock it first waits for a pending fast-return cleanup of a previous
    ``direct_command``.
    """

    @functools.wraps(method)
    def wrapper(self: Any, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        with self._hardware_lock:
            self._join_cleanup()
            return method(self, *args, **kwargs)

    return wrapper


class ChannelCommand(TypedDict):
    """
    Per-channel liquid-handling command parameters.

    Attributes:
        volume (float): Volume to move on the channel, in microlitres.
        liquid_class (str): Liquid-class key matching a calibration entry.

    """

    volume: float
    liquid_class: str


class OperationResult(NamedTuple):
    """
    Outcome of a fluid-control operation.

    Behaves as a ``(code, message)`` sequence for backward compatibility
    (``result[0]`` / ``result[1]``) while also exposing the named fields
    ``code`` and ``message``.

    Attributes:
        code (int): Status code — ``0`` clear, ``1`` error, ``2`` busy.
        message (str): Human-readable description of the outcome.

    Examples:
        Read the outcome by field name:

        >>> result = pipettor.pickup_tips(duration=0.5)
        >>> result.message
        'Tips picked up successfully'
        >>> result.code
        0

        The fields are also available positionally for backward compatibility:

        >>> code, message = result
        >>> result[0], result[1]
        (0, 'Tips picked up successfully')

    """

    code: int
    message: str


class FluidControl(ABC):  # noqa: B024
    """Marker base class for all fluid-control implementations."""

    pass


def _slope_intercept_func(channel_index_coeff: float, offset: float) -> Callable[[float], float]:
    """Return a linear ``slope * var + offset`` function of the active-channel count."""

    def slope_map(var: float) -> float:
        return channel_index_coeff * var + offset

    return slope_map


class TimingModel:
    """
    Builds and evaluates per-channel valve-opening-time functions from a calibration.

    Attributes:
        functions (dict): Nested mapping
            ``{liquid_class: {process: {channel: {"slope": fn, "intercept": fn}}}}``
            of callables parameterised by the active-channel count.

    """

    def __init__(self) -> None:
        """Initialize an empty timing-function store."""
        self.functions: dict = {}

    def build(self, calibration: dict) -> None:
        """
        Build timing functions for every liquid class and process in a calibration.

        Args:
            calibration (dict): Calibration mapping
                ``{liquid_class: {process: {flow_coefficients, volume_offset_coefficients, ...}}}``.

        """
        for liquid_class, processes in calibration.items():
            for process, entry in processes.items():
                coeffs: dict = {}
                for channel, value in entry["flow_coefficients"].items():
                    coeffs.setdefault(channel, {})["slope"] = _slope_intercept_func(
                        value["channel_index_coeff"], value["flow_offset"]
                    )
                for channel, value in entry["volume_offset_coefficients"].items():
                    coeffs.setdefault(channel, {})["intercept"] = _slope_intercept_func(
                        value["channel_index_coeff"], value["volume_offset"]
                    )
                self.functions.setdefault(liquid_class, {})[process] = coeffs

    def opening_time_for(
        self, channel: int, volume: float, active_channels: int, liquid_class: str, process: str
    ) -> int:
        """
        Compute the valve-opening time in milliseconds for a channel command.

        Args:
            channel (int): Channel ID.
            volume (float): Requested volume in microlitres.
            active_channels (int): Number of active channels driving the model.
            liquid_class (str): Liquid-class key.
            process (str): Process key (e.g. ``"dispense"`` or ``"aspirate"``).

        Returns:
            int: Valve-opening time in milliseconds.

        """
        coeffs = self.functions[liquid_class][process][str(channel)]
        return int(coeffs["slope"](active_channels) * volume + coeffs["intercept"](active_channels))


class PressureOverLiquidControl(FluidControl):
    """
    Abstract Pressure Over Liquid Control.

    Attributes:
        component_type (str): Class identifier for this component
            (e.g. ``"dispenser"`` or ``"pipettor"``). Used for logging.
        is_static (bool): Boolean delineated a statically mounted PoLControl device.

    """

    component_type: str = ""
    is_static: bool
    _STATIC_ERROR = (
        "Axis not configured, this instance of the fluid controller is configured to be static. "
        "Pass in the attachment axis to the constructor during instantiation or specify the attached "
        "axis via the configuration file if this was done in error."
    )

    def __new__(
        cls,
        config: dict | str | Path | None = None,
        component_id: str | None = None,
        mount_arm: Axis | None = None,  # TODO: instantiation has referencing ON. BAD?
        disable_axes: tuple[Axis, ...] = (),
        pressure_control: PGVA | None = None,
        valve_control: VAEM | None = None,
        registry: RuntimeRegistry | None = None,
    ):
        """Resolve ordinary config-backed construction through a shared runtime."""
        if cls is PressureOverLiquidControl:
            return super().__new__(cls)
        if config is None:
            if registry is not None:
                raise ValueError("config is required when joining a shared registry")
            return super().__new__(cls)
        if config is None and (pressure_control is not None or valve_control is not None):
            return super().__new__(cls)

        name = component_id or f"{cls.component_type}_1"
        owns_runtime = registry is None
        runtime = registry if registry is not None else RuntimeRegistry(config)
        options = {
            key: value
            for key, value in {
                "mount_arm": mount_arm,
                "disable_axes": disable_axes if disable_axes else None,
                "pressure_control": pressure_control,
                "valve_control": valve_control,
            }.items()
            if value is not None
        }
        try:
            instance = runtime.resolve(
                name,
                cls.component_type,
                source=config if registry is not None else None,
                options=options,
            )
            for attribute in ("mount_arm", "pressure_control", "valve_control"):
                supplied = options.get(attribute)
                if supplied is not None and getattr(instance, attribute, None) is not supplied:
                    raise ValueError(f"Component {name!r} is already initialized with a different {attribute}")
            if disable_axes:
                existing_axes = tuple(getattr(instance, "disable_axes", ()))
                if len(existing_axes) != len(disable_axes) or any(
                    existing is not supplied for existing, supplied in zip(existing_axes, disable_axes, strict=True)
                ):
                    raise ValueError(f"Component {name!r} is already initialized with different disable_axes")
        except Exception:
            _close_failed_runtime(runtime, owns_runtime)
            raise
        instance._registry_owner = owns_runtime
        return instance

    @classmethod
    def _from_component_data(
        cls,
        component_id: str,
        component: dict,
        *,
        mount_arm: Axis | None = None,
        disable_axes: tuple[Axis, ...] = (),
        pressure_control: PGVA | None = None,
        valve_control: VAEM | None = None,
    ):
        """Create an instance directly from an already-selected component mapping."""
        instance = object.__new__(cls)
        instance._initialize_component_data(
            component_id,
            component,
            mount_arm=mount_arm,
            disable_axes=disable_axes,
            pressure_control=pressure_control,
            valve_control=valve_control,
        )
        return instance

    def _initialize_component_data(
        self,
        component_id: str,
        component: dict,
        *,
        mount_arm: Axis | None = None,
        disable_axes: tuple[Axis, ...] = (),
        pressure_control: PGVA | None = None,
        valve_control: VAEM | None = None,
    ) -> None:
        """Initialize runtime state from the selected component without reparsing it."""
        if type(self) is PressureOverLiquidControl:
            raise TypeError(
                "PressureOverLiquidControl is an abstract base and cannot be instantiated directly; "
                "use a concrete subclass such as Dispenser, Aspirator, or Pipettor."
            )

        self.component_id = component_id
        self._hardware_lock = threading.RLock()
        self._cleanup_thread: threading.Thread | None = None
        self._cleanup_failed_channels: list[int] | None = None
        self.registry: RuntimeRegistry | None = None
        self._runtime_registry: RuntimeRegistry | None = None
        self._registry_owner = False
        self._owned_controllers: list[tuple[str, object]] = []
        self._closed = False
        self.config = component
        self._pressure_generator = component["control_modules"]["pressure_generator"]
        self._valve_module = component["control_modules"]["valve"]
        self.active_channels = self._valve_module["active_valve_terminals"]
        self.active_valve_count = len(self.active_channels)
        self.channel_count = component["fluid-channel-count"]
        self.valve_error_handling = all(
            valve_info["type"]["error-handling"] for valve_info in self._valve_module["valve_type"].values()
        )
        logger.info(f"Initializing {self.component_type} (id={component_id!r})")

        try:
            if pressure_control is not None:
                self.pressure_control = pressure_control
            else:
                self._init_pressure_control()

            if valve_control is not None:
                self.valve_control = valve_control
                self._set_valve_error_handling()
            else:
                self._init_valve_control()

            self.fluid_control_status = Status()
            self.mount_arm: Axis | None = mount_arm
            self.is_static = mount_arm is None
            self.disable_axes = disable_axes
            for valve in self.active_channels:
                self.valve_control.deselect_valve(valve_id=valve)
            self.set_pressures()
            self.timing_model = TimingModel()
            self.timing_model.build(self.config["calibration"])
            self.valve_control_timing_functions = self.timing_model.functions
            logger.info(
                f"{self.component_type} initialization complete — channels={self.active_channels}, "
                f"liquid_classes={list(self.config['calibration'].keys())}, "
                f"static={self.is_static}"
            )
        except Exception:
            self._close_owned_controllers()
            raise

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Enforce that every concrete subclass declares a non-empty ``component_type``."""
        super().__init_subclass__(**kwargs)
        if not cls.component_type:
            raise TypeError(f"{cls.__name__} must define a non-empty 'component_type' class attribute")

    def __init__(
        self,
        config: dict | str | Path,
        component_id: str | None = None,
        # TODO: Optional args to directly pass in existing pressure and valve control and skip config
        mount_arm: Axis | None = None,  # TODO: Take from config
        disable_axes: tuple[Axis, ...] = (),  # TODO: Take from config
        pressure_control: PGVA | None = None,
        valve_control: VAEM | None = None,
        registry: RuntimeRegistry | None = None,
    ) -> None:
        """
        Initialize a pressure-over-liquid fluid control module.

        Args:
            config (dict): Full instrument configuration dict; the component
                keyed by ``component_id`` is extracted and used.
            mount_arm: Axis object used for tip pickup/eject motion. If ``None``
                the instance is treated as static. Defaults to None.
            disable_axes (tuple): Axes to disable during tip engagement moves.
                Defaults to ``()``.
            component_id (str | None): Instance name used to look up this component
                inside ``config["components"]``. Defaults to ``f"{component_type}_1"``.
            pressure_control: Instance of already-instantiated pressure control device.
                Opinionated choice that this is a PGVA with some support for
                PLC-controlled VEAB at present.
            valve_control: Instance of already-instantiated valve control device.
                Opinionated choice that this is a VAEM with some support for single valves controlled
                by the DO pin on the PGVA at present.
            registry: Optional shared runtime. Config-backed construction joins this runtime;
                supplied controllers are used for first construction and remain caller-owned.

        Examples:
            Construct from a configuration dict (the library opens the hardware
            connections for the selected component):

            >>> import json
            >>> from fluid_control import Dispenser, load_example_config
            >>> dispenser = Dispenser(config=load_example_config(), component_id="dispenser_2")
            >>> dispenser.close()

        """
        if type(self) is PressureOverLiquidControl:
            raise TypeError(
                "PressureOverLiquidControl is an abstract base and cannot be instantiated directly; "
                "use a concrete subclass such as Dispenser, Aspirator, or Pipettor."
            )
        if self._runtime_registry is not None:
            # The provider selected and initialized this instance in __new__.
            return
        raise ValueError("Fluid-control components must be created through a configurator provider")

    def set_pressures(self) -> None:
        """Populate ``self.pressures`` from the calibration config for each liquid class and process."""
        self.pressures = {
            liquid_class: {process: entry["parameters"]["pressure"] for process, entry in processes.items()}
            for liquid_class, processes in self.config["calibration"].items()
        }

    def get_liquid_classes(self) -> KeysView[str]:
        """
        Return the liquid-class keys present in the current calibration config.

        Examples:
            >>> list(dispenser.get_liquid_classes())
            ['water', 'ethylene-glycol10%']

        """
        return self.config["calibration"].keys()

    def _init_pressure_control(self) -> None:
        """Initialize the PGVA pressure controller from the device configuration."""
        module = self._pressure_generator
        iface = module["interface"]
        name = module["name"]
        logger.debug(f"Initializing Pressure Controller {name}.")
        if "pgva" not in name:
            raise NotImplementedError("Pressure control without a PGVA is not implemented")

        self.pressure_control_config = PGVATCPConfig(
            interface=iface["type"],
            unit_id=module["uuid"],
            ip=iface["ip"],
            port=iface["port"],
        )
        self.pressure_control = PGVA(config=self.pressure_control_config)
        self._owned_controllers.append(("pressure", self.pressure_control))
        logger.debug(f"Pressure controller {name} initialized at {iface['ip']}:{iface['port']}")

    def _init_valve_control(self) -> None:
        """Initialize the VAEM valve controller from the device configuration."""
        module = self._valve_module
        iface = module["interface"]
        name = module["name"]
        logger.debug(f"Initializing valve control module {name}.")
        if "vaem" not in name:
            raise NotImplementedError("Pressure control without a VAEM is not implemented")

        self.valve_control_config = VAEMTCPConfig(
            interface=iface["type"],
            unit_id=1,
            ip=iface["ip"],
            port=iface["port"],
        )
        self.valve_control = VAEM(config=self.valve_control_config)
        self._owned_controllers.append(("valve", self.valve_control))
        logger.debug(f"Valve controller {name} initialized at {iface['ip']}:{iface['port']}")
        self._set_valve_error_handling()

    def _set_valve_error_handling(self) -> None:
        """Apply the aggregate valve error-handling setting to the valve controller."""
        name = self._valve_module["name"]
        self._valve_error_handling_status = self.valve_error_handling
        self.valve_control.set_error_handling(activate=int(self._valve_error_handling_status))
        logger.debug(f"Valve controller {name} module-set error handling status: {self._valve_error_handling_status}")
        logger.debug(
            f"Valve controller {name} actual error handling status: {self.valve_control.get_error_handling_status()}"
        )

    def set_new_calibration(self, calib: dict) -> None:
        """
        Replace the calibration config and rebuild the valve-timing functions.

        Args:
            calib (dict): Calibration mapping in the same format as the config
                file's ``"calibration"`` key
                (``{liquid_class: {process: {flow_coefficients, ...}}}``).

        Examples:
            >>> new_calibration = {
            ...     "water": {
            ...         "dispense": {
            ...             "flow_coefficients": {"1": {"channel_index_coeff": 0.0, "flow_offset": 0.84}},
            ...             "volume_offset_coefficients": {"1": {"channel_index_coeff": 0.31, "volume_offset": -4.9}},
            ...             "parameters": {"pressure": 70},
            ...         }
            ...     }
            ... }
            >>> dispenser.set_new_calibration(new_calibration)

        """
        self.config["calibration"] = calib
        self.timing_model.build(self.config["calibration"])

    def _slope_intercept_func(self, channel_index_coeff: float, volume_offset: float) -> Callable[[float], float]:
        """Return a linear ``slope * var + offset`` function of the active-channel count."""
        return _slope_intercept_func(channel_index_coeff, volume_offset)

    def _set_timing(self, channel: int, volume: float, active_channels: int, liquid_class: str, process: str) -> int:
        """
        Program the VAEM valve opening time for a channel command.

        A channel whose volume is zero, or whose computed time is not positive, is
        deselected and not programmed, so it does not fire.

        Args:
            channel (int): Channel ID.
            volume (float): Volume in microlitres.
            active_channels (int): Number of active channels (1 to 8 for VAEM).
            liquid_class (str): Liquid-class key.
            process (str): Process key (e.g. ``"aspirate"`` or ``"dispense"``).

        Returns:
            int: The programmed valve-opening time in milliseconds, or ``0`` if the
            channel was skipped.

        """
        opening_time = self.timing_model.opening_time_for(channel, volume, active_channels, liquid_class, process)
        if volume == 0 or opening_time <= 0:
            if volume > 0:
                logger.warning(
                    f"Channel {channel}: {volume} uL gives opening_time={opening_time}ms; channel skipped (not fired)"
                )
            self.valve_control.deselect_valve(valve_id=channel)
            return 0
        self.valve_control.select_valve(valve_id=channel)
        logger.debug(f"Channel {channel}: opening_time={opening_time}ms")
        self.valve_control.set_valve_switching_time(valve_id=channel, opening_time=opening_time)
        return opening_time

    def _validate_liquid_class(self, liquid_class: str) -> None:
        current_classes = self.get_liquid_classes()
        if liquid_class not in current_classes:
            raise ValueError(f"""Liquid class {liquid_class} not contained in current configuration \
                Current configuration contains {tuple(current_classes)}.
            """)

    def _validate_liquid_dict(self, liquid_dict: dict[int, ChannelCommand]) -> None:
        """Validate every channel before any valve I/O, so a bad entry cannot leave earlier channels selected."""
        for channel, command_params in liquid_dict.items():
            self._validate_liquid_class(liquid_class=command_params["liquid_class"])
            self._validate_channel_command((channel, command_params["volume"]))

    @_hardware_locked
    def _handle_liquid(self, liquid_dict: dict[int, ChannelCommand], process: str) -> OperationResult:
        logger.info(
            f"HANDLE LIQUID START: process={process}, "
            f"channels={list(liquid_dict.keys())}, "
            f"volumes={[p['volume'] for p in liquid_dict.values()]}"
        )
        self.fluid_control_status.set_busy()
        # TODO: Mix command doesn't work well with this formulation of the liquid handlinng algorithm
        hardware_touched = False
        try:
            longest_open_time = 0
            liquid_class: str | None = None
            # The valves fired together share one pressure supply, so the timing model is evaluated
            # at the number of channels in this command, not the number of configured terminals.
            # Zero-volume channels are skipped by _set_timing, so they are not counted.
            firing_channels = sum(1 for command in liquid_dict.values() if command["volume"] > 0)

            self._validate_liquid_dict(liquid_dict)
            hardware_touched = True
            for channel, command_params in liquid_dict.items():
                liquid_class = command_params["liquid_class"]
                logger.debug(f"Valve controller status before configuring timing for channel {channel}")
                vc_status = self.valve_control.get_status()
                logger.debug(f"{vc_status}")
                new_time = self._set_timing(
                    channel=channel,
                    volume=command_params["volume"],
                    active_channels=firing_channels,
                    liquid_class=liquid_class,
                    process=process,
                )
                longest_open_time = max(new_time, longest_open_time)
            if liquid_class is None:
                raise ValueError("At least one channel command is required")
            if longest_open_time == 0:
                logger.info(f"No channel has a positive {process} opening time; nothing fired")
                self.fluid_control_status.set_clear()
                return OperationResult(
                    self.fluid_control_status.get_status(),
                    f"{process}".capitalize() + " skipped: no channel to fire",
                )
            logger.debug(f"Waiting for {process} pressure: {self.pressures[liquid_class][process]}")
            self._wait_output_pressure(
                self.pressures[liquid_class][process]
            )  # This will use the presssure for the last liquid class which isn't technically correct.
            # Need to group timing commands by liquid class, set pressure and execute for "correct" operation. In practice, this will never happen though.
            # Could also throw error when multiple liquid classes are part of input and say this is not strictly supported. Would need seperate pressure control modules or separable pressure reservoirs with in and out valves.

            logger.debug("Opening valve (waiting for readiness)")
            if process == "dispense":
                repeat = True  # TODO: What is this doing? Why is this here?
                while repeat:
                    self.valve_control.open_selected_valves()
                    status = self.valve_control.get_status()
                    if status["Readiness"] == 0:
                        repeat = False
            else:
                self.valve_control.open_selected_valves()
            logger.debug("Valve controller status after opening valve")
            vc_status = self.valve_control.get_status()
            logger.debug(f"{vc_status}")

            logger.debug(f"Waiting for valve timing to complete: {longest_open_time}ms")
            sleep(longest_open_time / 1000)
            # The host sleep can end before the VAEM has closed every valve; only change the
            # pressure once the controller reports ready (Readiness == 1) again.
            self._wait_valve_control_ready()
            self._wait_output_pressure(
                0
            )  # TODO: Is this necessary? What happens if we hold the closed valves at pressure over time?
            for channel, _ in liquid_dict.items():
                logger.debug(f"Deselecting valve {channel} (VC channel {channel})")
                self.valve_control.deselect_valve(channel)
            self.fluid_control_status.set_clear()
            logger.info("LIQUID HANDLING OPERATION COMPLETE")
            return OperationResult(
                self.fluid_control_status.get_status(),
                f"{process}".capitalize() + " process executed successfully",
            )
        except Exception as e:
            self.fluid_control_status.set_error()
            logger.error(f"LIQUID HANDLING OPERATION FAILED: {e}")
            if hardware_touched:
                self._cleanup_after_failure(liquid_dict, neutral_pressure=0)
            raise

    def _validate_direct_command(self, channel_times: dict[int, int], pressure: int, settle_s: float) -> None:
        """Validate a direct command completely before any valve or pressure I/O."""
        self._validate_pressure(pressure)
        if not math.isfinite(settle_s) or settle_s < 0:
            raise ValueError(f"settle_s must be a finite number of seconds >= 0, got {settle_s!r}")
        for channel, opening_time in channel_times.items():
            self._validate_channel(channel)
            self._validate_opening_time(opening_time, channel)

    @_hardware_locked
    def direct_command(
        self, channel_times: dict[int, int], pressure: int, fast_return: bool = False, settle_s: float = 0.0
    ) -> OperationResult:
        """
        Send raw pressure and valve-timing commands, bypassing volume calibration.

        Direct command of pressure and valve controllers. Used to *build* calibration.

        Args:
            channel_times (dict): Mapping of channel ID to valve opening time in ms.
            pressure (int): Output pressure in mbar to hold during the operation.
            fast_return (bool): If ``True``, return as soon as the valves have closed:
                the neutral-pressure write (-1 mbar, not awaited) and the deselects run
                in a background thread, and the next hardware call on this instance
                waits for them first. Lets the caller lift the tips out of the liquid
                without waiting for the pressure to settle. Defaults to ``False``
                (block until -1 mbar is reached and the valves are deselected).
            settle_s (float): Extra time in seconds to hold the pressure after it has
                reached the target band, just before the valves open. Lets calibration
                runs reproduce a fixed settle; must be finite and >= 0. Defaults to 0.

        Returns:
            list: ``[status_code, message]`` describing the outcome.

        Examples:
            Open channel 1 for 120 ms at 70 mbar (used to gather calibration data):

            >>> result = dispenser.direct_command(channel_times={1: 120}, pressure=70)
            >>> result.code
            0
            >>> result.message
            'Direct command executed successfully'

        """
        logger.info(f"DIRECT COMMAND START: {channel_times}")
        hardware_touched = False
        try:
            self.fluid_control_status.set_busy()
            self._validate_direct_command(channel_times, pressure, settle_s)
            hardware_touched = True
            logger.debug(f"Setting pressure: {pressure} mbar")
            self._wait_output_pressure(pressure)

            longest_open_time = 0
            for channel, opening_time in channel_times.items():
                self.valve_control.select_valve(valve_id=channel)
                self.valve_control.set_valve_switching_time(valve_id=channel, opening_time=opening_time)
                longest_open_time = max(opening_time, longest_open_time)
                logger.debug(f"Channel {channel} (Valve contoller {channel}): opening_time={opening_time}ms")
            if settle_s > 0:
                sleep(settle_s)
            self.valve_control.open_selected_valves()
            # Let the longest valve time elapse before polling: a Readiness == 1 read taken before
            # the VAEM has gone busy would otherwise end the wait while the valves are still open.
            sleep(longest_open_time / 1000)
            # Wait for valve operation to complete (Readiness==1 means ready)
            deadline = monotonic() + _DEFAULT_WAIT_TIMEOUT_S
            while True:
                status = self.valve_control.get_status()
                if status["Readiness"] == 1:
                    break
                if monotonic() > deadline:
                    raise TimeoutError(
                        f"Timed out after {_DEFAULT_WAIT_TIMEOUT_S}s waiting for valve readiness in direct_command"
                    )
                sleep(_WAIT_POLL_INTERVAL_S)
            if fast_return:
                self._start_cleanup(list(channel_times))
                self.fluid_control_status.set_clear()
                logger.info("DIRECT COMMAND COMPLETE (cleanup in background)")
                return OperationResult(self.fluid_control_status.get_status(), "Direct command executed successfully")
            # Return pressure to neutral and wait for it to stabilize
            self._wait_output_pressure(_DIRECT_COMMAND_NEUTRAL_MBAR)
            for channel in channel_times:
                self.valve_control.deselect_valve(channel)

            self.fluid_control_status.set_clear()
            logger.info("DIRECT COMMAND COMPLETE")
            return OperationResult(self.fluid_control_status.get_status(), "Direct command executed successfully")
        except Exception as e:
            logger.error(f"DIRECT COMMAND FAILED: {e}")
            self.fluid_control_status.set_error()
            if hardware_touched:
                self._cleanup_after_failure(channel_times, neutral_pressure=_DIRECT_COMMAND_NEUTRAL_MBAR)
            return OperationResult(self.fluid_control_status.get_status(), str(e))

    def _cleanup_after_failure(self, channels: Iterable[int], neutral_pressure: int) -> None:
        """Best effort after a failed operation: deselect the channels and write a neutral pressure.

        Leaves the next operation a clean start instead of valves still selected (and timed) and
        the line held at the shot pressure. Failures here are logged, never raised, so the
        original error reaches the caller.
        """
        for channel in channels:
            if channel not in self.active_channels:
                continue
            try:
                self.valve_control.deselect_valve(channel)
            except Exception:
                logger.warning(f"Failed to deselect valve {channel} after a failed operation", exc_info=True)
        try:
            self.pressure_control.set_output_pressure(pressure=neutral_pressure)
        except Exception:
            logger.warning(f"Failed to set {neutral_pressure} mbar after a failed operation", exc_info=True)

    def _cleanup_after_direct_command(self, channels: list[int]) -> None:
        """Write the neutral pressure (without waiting) and deselect ``channels``."""
        self.pressure_control.set_output_pressure(pressure=_DIRECT_COMMAND_NEUTRAL_MBAR)
        for channel in channels:
            self.valve_control.deselect_valve(channel)

    def _start_cleanup(self, channels: list[int]) -> None:
        """Run the post-direct_command cleanup in a daemon thread joined by the next call."""

        def run() -> None:
            try:
                self._cleanup_after_direct_command(channels)
            except Exception:
                logger.error("Fast-return cleanup failed; the next call retries it", exc_info=True)
                self._cleanup_failed_channels = channels

        self._cleanup_thread = threading.Thread(target=run, name="fluid-control-cleanup", daemon=True)
        self._cleanup_thread.start()

    def _join_cleanup(self) -> None:
        """Wait for a pending fast-return cleanup; retry it once in this thread if it failed.

        Raises:
            TimeoutError: If the cleanup thread is still running after ``_CLEANUP_JOIN_TIMEOUT_S``.
        """
        thread = self._cleanup_thread
        if thread is None or thread is threading.current_thread():
            return
        thread.join(timeout=_CLEANUP_JOIN_TIMEOUT_S)
        if thread.is_alive():
            raise TimeoutError(f"Fast-return cleanup still running after {_CLEANUP_JOIN_TIMEOUT_S}s")
        self._cleanup_thread = None
        channels, self._cleanup_failed_channels = self._cleanup_failed_channels, None
        if channels is not None:
            try:
                self._cleanup_after_direct_command(channels)
            except Exception:
                logger.error("Retry of the fast-return cleanup failed", exc_info=True)
                self.fluid_control_status.set_error()

    def dispense(self, dispense_dict: dict[int, ChannelCommand]) -> OperationResult:
        """
        Dispense liquid across the given channels.

        This default implementation is overridden by
        [`DispenseMixin`][fluid_control.capabilities.DispenseMixin]. Devices that do not
        compose that mixin do not support dispensing.

        Args:
            dispense_dict (dict[int, ChannelCommand]): Mapping of channel ID to command.

        Raises:
            NotImplementedError: Always, unless overridden by a capability mixin.

        """
        raise NotImplementedError(f"{type(self).__name__} does not support dispensing.")

    def aspirate(self, aspirate_dict: dict[int, ChannelCommand]) -> OperationResult:
        """
        Aspirate liquid across the given channels.

        This default implementation is overridden by
        [`AspirateMixin`][fluid_control.capabilities.AspirateMixin]. Devices that do not
        compose that mixin do not support aspiration.

        Args:
            aspirate_dict (dict[int, ChannelCommand]): Mapping of channel ID to command.

        Raises:
            NotImplementedError: Always, unless overridden by a capability mixin.

        """
        raise NotImplementedError(f"{type(self).__name__} does not support aspiration.")

    def mix(self, mix_dict: dict[int, ChannelCommand], cycles: int) -> OperationResult:
        """
        Mix liquid by repeated aspirate/dispense on the given channels.

        This default implementation is overridden by
        [`MixMixin`][fluid_control.capabilities.MixMixin]. Devices that do not
        compose that mixin do not support mixing.

        Args:
            mix_dict (dict[int, ChannelCommand]): Mapping of channel ID to command.
            cycles (int): Number of aspirate/dispense cycles to execute.

        Raises:
            NotImplementedError: Always, unless overridden by a capability mixin.

        """
        raise NotImplementedError(f"{type(self).__name__} does not support mixing.")

    def pickup_tips(self, duration: float) -> OperationResult:
        """
        Pick up tips using the mount arm.

        This default implementation is overridden by
        [`TipHandlingMixin`][fluid_control.capabilities.TipHandlingMixin]. Devices that do not
        compose that mixin do not support tip pickup.

        Args:
            duration (float): Duration in seconds of each downward jog toward the tips.

        Returns:
            OperationResult: ``(code, message)`` describing the outcome.

        Raises:
            NotImplementedError: Always, unless overridden by a capability mixin.

        """
        raise NotImplementedError(f"{type(self).__name__} does not support tip pickup.")

    def eject_tips(self) -> OperationResult:
        """
        Eject tips using pneumatic actuation.

        This default implementation is overridden by
        [`TipHandlingMixin`][fluid_control.capabilities.TipHandlingMixin]. Devices that do not
        compose that mixin do not support tip ejection.

        Returns:
            OperationResult: ``(code, message)`` describing the outcome.

        Raises:
            NotImplementedError: Always, unless overridden by a capability mixin.

        """
        raise NotImplementedError(f"{type(self).__name__} does not support tip ejection.")

    def _pressure_status_dispatch(self) -> dict | None:
        """Return the pressure controller status word, or ``None`` if unsupported."""
        pressure_control = self.pressure_control
        if hasattr(pressure_control, "get_status_word"):
            return pressure_control.get_status_word()
        return None

    @_hardware_locked
    def get_status(self) -> dict:
        """
        Return the status of the fluid_control.

        Examples:
            >>> status = dispenser.get_status()
            >>> status["fluid_control_status"]
            0

        """
        status = {
            "pressure": self._pressure_status_dispatch(),
            "valve": self.valve_control.get_status(),
            "fluid_control_status": self.fluid_control_status.get_status(),
        }
        logger.debug(f"get_status: {status}")
        return status

    def _wait_output_pressure(self, pressure: int, timeout: float = _DEFAULT_WAIT_TIMEOUT_S) -> None:
        logger.debug(f"Setting and waiting for pressure: {pressure}")
        logger.debug(f"Calling set_output_pressure({pressure})")
        self.pressure_control.set_output_pressure(pressure=pressure)
        logger.debug("set_output_pressure returned, starting poll loop")
        deadline = monotonic() + timeout
        while True:
            current = self.pressure_control.get_output_pressure()
            if math.isclose(current, pressure, abs_tol=1):
                logger.debug(f"Pressure reached: {current}")
                break
            if monotonic() > deadline:
                raise TimeoutError(
                    f"Timed out after {timeout}s waiting for output pressure to reach {pressure} (last read {current})"
                )
            sleep(_WAIT_POLL_INTERVAL_S)
        return None

    def _wait_valve_control_ready(self, timeout: float = _DEFAULT_WAIT_TIMEOUT_S) -> None:
        logger.debug("Waiting for valve control ready")
        deadline = monotonic() + timeout
        while True:
            status = self.valve_control.get_status()
            if status["Readiness"]:
                break
            if monotonic() > deadline:
                raise TimeoutError(f"Timed out after {timeout}s waiting for valve control readiness")
            sleep(_WAIT_POLL_INTERVAL_S)

    def _require_arm(self) -> Axis:
        """
        Return the configured motion axis, raising if the instance is static.

        Returns:
            Axis: The configured mount arm.

        Raises:
            NotImplementedError: If no motion axis is configured (static instance).

        """
        if self.mount_arm is None:
            raise NotImplementedError(self._STATIC_ERROR)
        return self.mount_arm

    def _disable_lateral_axes(self) -> None:
        logger.debug("Disabling target axes")
        self._require_arm()

        for axis in self.disable_axes:
            axis.acknowledge_faults()
            axis.disable_powerstage()

    def _enable_lateral_axes(self) -> None:
        logger.debug("Enabling the axes in action disable list")
        self._require_arm()
        for axis in self.disable_axes:
            axis.acknowledge_faults()
            axis.enable_powerstage()

    # TODO change to dictionary input
    # TODO change error handling with more clarification of error
    # TODO CHANGE PROTO TO HANDLE MIX WITH CYCLES

    def _validate_channel_command(self, chan_vol: tuple[int, float]) -> None:
        (channel, volume) = chan_vol
        self._validate_volume(volume, channel)
        self._validate_channel(channel)

    def _validate_volume(self, volume: float, channel: int) -> None:
        if volume < 0:
            raise ValueError(
                f"Error: Volume must greater than or equal to zero. \
                Input volume: {volume} on channel {channel}"
            )

    def _validate_channel(self, channel: int) -> None:
        if channel not in self.active_channels:
            raise ValueError(
                f"Error: Channel numbers must have an ID contained \
            in the active channel configuration parameter. Requested channel \
            {channel} (type: {type(channel)})received, current active channel config has channels \
            {self.active_channels}."
            )

    def _validate_opening_time(self, time: int, channel: int) -> None:
        if time <= 0:
            raise ValueError(
                f"Error: Valve opening time must greater than zero. Input time: {time} on channel {channel}"
            )

    def _validate_pressure(self, pressure: int) -> None:
        pass
        # TODO: Make sure pressure limits are exposed in e.g. pgva library and read them in to compare here

    def __repr__(self) -> str:
        """Return representation of control class."""
        return f"{type(self).__name__}: component_type={self.component_type!r}, component_id={self.component_id} "

    def __len__(self) -> int:
        """Return the number of fluid channels."""
        return self.channel_count

    def __iter__(self) -> Iterator[int]:
        """Iterate over active channel IDs."""
        return iter(self.active_channels)

    def __contains__(self, channel: int) -> bool:
        """Return True if channel is an active channel."""
        return channel in self.active_channels

    def __eq__(self, other: object) -> bool:
        """Return True if both instances represent the same hardware controller."""
        if not isinstance(other, PressureOverLiquidControl):
            return NotImplemented
        return self.component_type == other.component_type and self.config == other.config

    def __hash__(self) -> int:
        """Return hash derived from component type and config."""
        return hash((self.component_type, json.dumps(self.config, sort_keys=True)))

    @staticmethod
    def _close_controller_connection(controller_kind: str, controller: object) -> None:
        """Close one controller's installed backend connection when available.

        Args:
            controller_kind: Controller category, either ``"pressure"`` or ``"valve"``.
            controller: Controller wrapper created by this instance.

        Raises:
            Exception: Propagates a backend close failure to the lifecycle caller.
        """
        backend = getattr(controller, "_backend", None)
        if controller_kind == "pressure":
            client = getattr(backend, "client", None)
            close = getattr(client, "close", None)
        else:
            close = getattr(backend, "close_client", None)
        if callable(close):
            close()
            return

        fallback_close = getattr(controller, "close", None)
        if callable(fallback_close):
            fallback_close()

    def _close_owned_controllers(self) -> None:
        """Close internally-created controller connections once, logging failures."""
        closed_ids: set[int] = set()
        for controller_kind, controller in reversed(self._owned_controllers):
            if id(controller) in closed_ids:
                continue
            closed_ids.add(id(controller))
            try:
                self._close_controller_connection(controller_kind, controller)
            except Exception:
                logger.warning("Failed to close owned %s controller", controller_kind, exc_info=True)

    def close(self) -> None:
        """Return hardware to a safe state and close internally-owned connections.

        The method is idempotent. Controllers supplied through ``pressure_control``
        or ``valve_control`` are never closed by this method.
        """
        if self._runtime_registry is not None:
            if self._registry_owner:
                self._runtime_registry.close()
            return
        self._close_runtime_resources()

    @_hardware_locked
    def _close_runtime_resources(self) -> None:
        """Return this component to a safe state and release its controllers."""
        if self._closed:
            return
        self._closed = True

        try:
            self.pressure_control.set_output_pressure(0)
        except Exception:
            logger.warning("Failed to return pressure to zero during close", exc_info=True)
        try:
            for valve in range(1, self.channel_count + 1):
                self.valve_control.deselect_valve(valve_id=valve)
        except Exception:
            logger.warning("Failed to deselect valves during close", exc_info=True)
        if hasattr(self, "fluid_control_status"):
            self.fluid_control_status.set_clear()
        self._close_owned_controllers()

    def __enter__(self):
        """Entry for context manager."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool:
        """Return hardware to a safe state on context exit."""
        self.close()
        return False


class StatusCode(IntEnum):
    """
    Fluid-control operation status codes.

    Members are int-compatible (``IntEnum``) so existing consumers that compare
    against or serialise the raw integers ``0``/``1``/``2`` continue to work.
    """

    CLEAR = 0
    ERROR = 1
    BUSY = 2


class Status:
    """
    Simple status code container used by fluid-control operations.

    Attributes:
        code (StatusCode): Current status — ``CLEAR`` (0), ``ERROR`` (1), or ``BUSY`` (2).
        message (str): Optional human-readable status message.

    """

    def __init__(self) -> None:
        """Initialise status to the clear (0) state."""
        self.code: StatusCode = StatusCode.CLEAR
        self.message = ""

    def get_status(self) -> int:
        """Return the current status code."""
        return int(self.code)

    def __repr__(self) -> str:
        """Return unambiguous string representation."""
        return f"Status(code={int(self.code)}, message={self.message!r})"

    def __str__(self) -> str:
        """Return human-readable status label."""
        return {
            StatusCode.CLEAR: "clear",
            StatusCode.ERROR: "error",
            StatusCode.BUSY: "busy",
        }.get(self.code, f"unknown({int(self.code)})")

    def __bool__(self) -> bool:
        """Return True when status is clear (0)."""
        return self.code == StatusCode.CLEAR

    def __eq__(self, other: object) -> bool:
        """Return True if status codes are equal; also supports comparison with int."""
        if isinstance(other, Status):
            return self.code == other.code
        if isinstance(other, int):
            return int(self.code) == other
        return NotImplemented

    def __hash__(self) -> int:
        """Return hash of the status code."""
        return hash(int(self.code))

    def set_clear(self) -> None:
        """Set status to clear (0)."""
        self.code = StatusCode.CLEAR

    def set_error(self) -> None:
        """Set status to error (1)."""
        self.code = StatusCode.ERROR

    def set_busy(self) -> None:
        """Set status to busy (2)."""
        self.code = StatusCode.BUSY
