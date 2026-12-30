#ifndef LIBREPAIR_REPAIR_H
#define LIBREPAIR_REPAIR_H

#include "common_cuda.h"

#include <ATen/ATen.h>

#include <pybind11/pybind11.h>
#include <vector>

at::Tensor trace_mesh_rays_cuda(
    at::Tensor triangles,
    at::Tensor ray_origins,
    at::Tensor ray_dirs,
    at::Tensor ignore_faces,
    double offset,
    double max_distance,
    int64_t max_bounces
);

at::Tensor boundary_edges_cuda(at::Tensor faces);

void bind_intersection_ops(pybind11::module_& module);
void bind_cell_repair_ops(pybind11::module_& module);

#endif
