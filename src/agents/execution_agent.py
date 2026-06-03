"""
JEDAI Execution Agent

Applies parameter changes from recommendations to design parameters.
"""

from __future__ import annotations

from src.core.schemas import DesignParameters, Recommendation
from src.utils.logger import get_logger

log = get_logger(__name__)


class ExecutionAgent:
    """
    Applies LLM/rule recommendations to design parameters safely.

    Usage:
        agent = ExecutionAgent()
        new_params = agent.apply(current_params, recommendations)
    """

    def __init__(self, bounds: dict | None = None) -> None:
        # Default parameter bounds if not provided
        self.bounds = bounds or {
            "pmos_width_nm": (45.0, 10000.0),
            "nmos_width_nm": (45.0, 10000.0),
            "pmos_length_nm": (45.0, 1000.0),
            "nmos_length_nm": (45.0, 1000.0),
            "supply_voltage_v": (0.5, 1.2),
            "load_capacitance_ff": (0.0, 1000.0),
            "num_stages": (1, 10),
            "finger_count": (1, 100),
        }

    def apply(
        self,
        params: DesignParameters,
        recommendations: list[Recommendation],
    ) -> DesignParameters:
        """
        Apply a list of recommendations to the parameters.

        Returns:
            A new DesignParameters instance with the applied changes.
        """
        if not recommendations:
            return params.model_copy()

        # Convert to dict for easier updating
        params_dict = params.model_dump()
        changes_applied = 0

        for rec in recommendations:
            param_name = rec.parameter

            if param_name not in params_dict:
                log.warning(
                    "unknown_parameter_in_recommendation",
                    parameter=param_name,
                )
                continue

            current_val = params_dict[param_name]
            recommended_val = rec.recommended_value

            # Apply bounds clamping
            if param_name in self.bounds:
                min_val, max_val = self.bounds[param_name]
                clamped_val = max(min_val, min(max_val, recommended_val))
                
                if clamped_val != recommended_val:
                    log.debug(
                        "value_clamped_to_bounds",
                        parameter=param_name,
                        original=recommended_val,
                        clamped=clamped_val,
                    )
                recommended_val = clamped_val
                
                # Integer casting for certain parameters
                if param_name in ("num_stages", "finger_count"):
                    recommended_val = int(round(recommended_val))

            # Update the dict
            params_dict[param_name] = recommended_val
            
            if current_val != recommended_val:
                log.info(
                    "parameter_updated",
                    parameter=param_name,
                    old_value=current_val,
                    new_value=recommended_val,
                    reason=rec.reason,
                )
                changes_applied += 1

        if changes_applied == 0:
            log.warning("no_parameters_were_changed_by_recommendations")

        # Create new Pydantic model with updated values
        return DesignParameters.model_validate(params_dict)
