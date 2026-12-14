"""vesuvius-windsync: Zero-GPU Helmholtz-Hodge 3D winding field solver & VC3D constraint generator."""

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
    "FORMAT_VERSION",
    "FieldConfig",
    "FieldSolveResult",
    "WindingField",
    "WindingStoreData",
    "export_point_collections",
    "generate_vc3d_constraints",
    "load_point_collections",
    "load_umbilicus",
    "load_winding_field",
    "load_winding_store",
    "save_winding_field",
    "save_winding_store",
    "solve_stage1_poisson",
    "solve_winding_field",
]
