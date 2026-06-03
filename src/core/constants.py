"""
JEDAI Global Constants

Central definitions for metric names, status enums, default paths, and
configuration keys used across all modules.
"""

from enum import Enum
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
RAW_DIR = DATA_DIR / "raw"
SAMPLE_INPUTS_DIR = DATA_DIR / "sample_inputs"
SAMPLE_OUTPUTS_DIR = DATA_DIR / "sample_outputs"

DEFAULT_DB_PATH = DATA_DIR / "jedai.db"
DEFAULT_TARGETS_PATH = CONFIGS_DIR / "targets.yaml"
DEFAULT_THRESHOLDS_PATH = CONFIGS_DIR / "thresholds.yaml"
DEFAULT_LLM_CONFIG_PATH = CONFIGS_DIR / "llm.yaml"

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class IterationStatus(str, Enum):
    """Status of a single optimization iteration."""
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    CONVERGED = "converged"
    STALLED = "stalled"
    CAPPED = "capped"


class StopReason(str, Enum):
    """Reason the optimization loop stopped."""
    TARGETS_MET = "all_targets_met"
    STALLED = "improvement_stalled"
    MAX_ITERATIONS = "max_iterations_reached"
    WAVEFORM_INVALID = "waveform_invalid"
    ERROR = "error"
    MANUAL = "manual_stop"


class MetricName(str, Enum):
    """Canonical metric names used across all agents."""
    # Waveform metrics
    FREQUENCY_MHZ = "frequency_mhz"
    DUTY_CYCLE = "duty_cycle"
    RISE_TIME_PS = "rise_time_ps"
    FALL_TIME_PS = "fall_time_ps"
    JITTER_PS = "jitter_ps"
    OVERSHOOT_PCT = "overshoot_pct"
    UNDERSHOOT_PCT = "undershoot_pct"

    # Simulation metrics
    DELAY_PS = "delay_ps"
    DYNAMIC_POWER_MW = "dynamic_power_mw"
    STATIC_POWER_MW = "static_power_mw"
    LEAKAGE_POWER_MW = "leakage_power_mw"
    GAIN_DB = "gain_db"
    BANDWIDTH_MHZ = "bandwidth_mhz"
    PHASE_MARGIN_DEG = "phase_margin_deg"
    SLEW_RATE_VUS = "slew_rate_vus"


class ParameterName(str, Enum):
    """Tunable design parameters."""
    PMOS_WIDTH_NM = "pmos_width_nm"
    NMOS_WIDTH_NM = "nmos_width_nm"
    PMOS_LENGTH_NM = "pmos_length_nm"
    NMOS_LENGTH_NM = "nmos_length_nm"
    SUPPLY_VOLTAGE_V = "supply_voltage_v"
    LOAD_CAPACITANCE_FF = "load_capacitance_ff"
    NUM_STAGES = "num_stages"
    FINGER_COUNT = "finger_count"


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_MAX_ITERATIONS = 20
DEFAULT_PATIENCE = 3
DEFAULT_MIN_IMPROVEMENT_PCT = 1.0
DEFAULT_QUALITY_SCORE_THRESHOLD = 40
