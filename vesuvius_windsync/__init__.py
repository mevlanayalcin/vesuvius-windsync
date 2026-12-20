"""vesuvius-windsync: Zero-GPU Helmholtz-Hodge 3D winding field solver & VC3D constraint generator."""

__version__ = "4.0.0"

from vesuvius_windsync.aniso_v4 import (
    AnisoV4Config,
    compute_structure_tensor_cell_centers,
    estimate_hodge_chirality_with_st,
    measure_ray_collinearity,
    separable_gauss3d,
    solve_winding_field_v4,
)
from vesuvius_windsync.field import (
    FieldConfig,
    FieldSolveResult,
    WindingField,
    generate_vc3d_constraints,
    solve_stage1_poisson,
    solve_winding_field,
)
from vesuvius_windsync.io import (
    ARTIFACT_TYPE,
    FORMAT_VERSION,
    WindingStoreData,
    export_point_collections,
    load_point_collections,
    load_umbilicus,
    load_winding_store,
    save_winding_store,
)

load_winding_field = WindingField.load


def save_winding_field(path, field: WindingField):
    return field.save(path)


__all__ = [
    "ARTIFACT_TYPE",
    "__version__",
    "AnisoV4Config",
    "FORMAT_VERSION",
    "FieldConfig",
    "FieldSolveResult",
    "WindingField",
    "WindingStoreData",
    "compute_structure_tensor_cell_centers",
    "estimate_hodge_chirality_with_st",
    "export_point_collections",
    "generate_vc3d_constraints",
    "load_point_collections",
    "load_umbilicus",
    "load_winding_field",
    "load_winding_store",
    "measure_ray_collinearity",
    "save_winding_field",
    "save_winding_store",
    "separable_gauss3d",
    "solve_stage1_poisson",
    "solve_winding_field",
    "solve_winding_field_v4",
]
