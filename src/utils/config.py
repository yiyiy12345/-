"""Configuration module — JSON-based config loading with dataclass validation."""

import json
import dataclasses
from dataclasses import dataclass, field
from typing import Any


@dataclass
class OptimizationConfig:
    """NSGA-II optimization parameters."""
    population_size: int = 20
    n_gen: int = 20
    seed: int = 42
    mutation_rate: float = 0.1
    crossover_rate: float = 0.9
    checkpoint_file: str = "checkpoint.pkl"
    resume: bool = False


@dataclass
class VariableConfig:
    """Design variable ranges and step sizes."""
    span_min: float = 6.0
    span_max: float = 12.0
    span_step: float = 0.5
    catenary_min: float = 10.0
    catenary_max: float = 13.0
    catenary_step: float = 0.2


@dataclass
class GeometryConfig:
    """3DM model paths and building configuration."""
    model_3dm: str = "object.3dm"
    arch_width: float = 3.0
    z_offsets: list = field(default_factory=lambda: [0.0, 0.0, 1.2, 1.2, 1.2, 1.2, 0.0, 0.0])


@dataclass
class SimulationConfig:
    """Environmental simulation parameters."""
    epw_file: str = "weather.epw"
    north_angle: float = 45.0
    wind_speed: float = 10.0
    wind_direction_degrees: float = 0.0
    wind_cd: float = 1.0


@dataclass
class OutputConfig:
    """Output control settings."""
    output_dir: str = "output"
    plot_dpi: int = 300
    pareto_front_size: int = 5
    export_csv: bool = True
    export_3dm: bool = True


@dataclass
class DaylightConfig:
    """Indoor daylight simulation parameters."""
    reflectivity: float = 0.5
    form_factor_adjacent: float = 0.15
    inter_reflection_iterations: int = 5


@dataclass
class Config:
    """Top-level configuration."""
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    variables: VariableConfig = field(default_factory=VariableConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    daylight: DaylightConfig = field(default_factory=DaylightConfig)


def _from_dict(dc_class: type, data: dict) -> Any:
    """Recursively construct a dataclass from a dict, providing friendly errors."""
    try:
        field_types = {f.name: f.type for f in dc_class.__dataclass_fields__.values()}
    except AttributeError:
        raise TypeError(f"{dc_class.__name__} is not a dataclass")

    kwargs: dict[str, Any] = {}
    for f_name, f_type in field_types.items():
        if f_name in data:
            val = data[f_name]
            # If the field type is itself a dataclass, recurse
            if hasattr(f_type, "__dataclass_fields__"):
                kwargs[f_name] = _from_dict(f_type, val)
            else:
                kwargs[f_name] = val
        else:
            # Check if field has a default
            default = dc_class.__dataclass_fields__[f_name].default
            if default is not dataclasses.MISSING:
                kwargs[f_name] = default
            elif dc_class.__dataclass_fields__[f_name].default_factory is not dataclasses.MISSING:
                kwargs[f_name] = dc_class.__dataclass_fields__[f_name].default_factory()
            else:
                raise ValueError(
                    f"Missing required field '{f_name}' in {dc_class.__name__}"
                )

    return dc_class(**kwargs)


def load_config(path: str) -> Config:
    """Load and validate configuration from a JSON file.

    Args:
        path: Path to the JSON configuration file.

    Returns:
        A validated Config dataclass instance.

    Raises:
        FileNotFoundError: If the JSON file does not exist.
        ValueError: If required fields are missing or variable constraints are violated.
        json.JSONDecodeError: If the JSON is malformed.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw: dict = json.load(f)

    # Strip keys starting with "_" (comments)
    clean = {k: v for k, v in raw.items() if not k.startswith("_")}

    config = _from_dict(Config, clean)

    # Variable constraint validation
    v = config.variables
    if v.span_min > v.span_max:
        raise ValueError(f"span_min ({v.span_min}) must be <= span_max ({v.span_max})")
    if v.span_step <= 0:
        raise ValueError(f"span_step must be positive, got {v.span_step}")
    if v.catenary_min > v.catenary_max:
        raise ValueError(
            f"catenary_min ({v.catenary_min}) must be <= catenary_max ({v.catenary_max})"
        )
    if v.catenary_step <= 0:
        raise ValueError(f"catenary_step must be positive, got {v.catenary_step}")

    # Optimization constraint validation
    o = config.optimization
    if o.population_size <= 0:
        raise ValueError(f"population_size must be positive, got {o.population_size}")
    if o.n_gen <= 0:
        raise ValueError(f"n_gen must be positive, got {o.n_gen}")

    return config
