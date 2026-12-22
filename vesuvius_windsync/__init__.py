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
from vesuvius_windsync.wsm_bridge import (
    WSMRayConfig,
    WSMNormalAccumulator,
    WSMv3Model,
    eigendecomp_q_3x3_numpy,
    eigendecomp_q_3x3_torch,
    extract_rays_from_tile,
    load_wsm_normals_npz,
    load_wsm_v3,
    merge_winding_stores,
    orient_tile_phase_outward,
    predict_wsm_v3_tile,
    run_wsm_v3_bridge_on_zarr,
    solve_winding_field_from_wsm,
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
    "WSMNormalAccumulator",
    "WSMRayConfig",
    "WSMv3Model",
    "compute_structure_tensor_cell_centers",
    "eigendecomp_q_3x3_numpy",
    "eigendecomp_q_3x3_torch",
    "estimate_hodge_chirality_with_st",
    "export_point_collections",
    "extract_rays_from_tile",
    "generate_vc3d_constraints",
    "load_point_collections",
    "load_umbilicus",
    "load_winding_field",
    "load_winding_store",
    "load_wsm_normals_npz",
    "load_wsm_v3",
    "measure_ray_collinearity",
    "merge_winding_stores",
    "orient_tile_phase_outward",
    "predict_wsm_v3_tile",
    "run_wsm_v3_bridge_on_zarr",
    "save_winding_field",
    "save_winding_store",
    "separable_gauss3d",
    "solve_stage1_poisson",
    "solve_winding_field",
    "solve_winding_field_from_wsm",
    "solve_winding_field_v4",
]
