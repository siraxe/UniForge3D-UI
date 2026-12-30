
#ifndef CUMESH_H
#define CUMESH_H

#include <cuda_runtime.h>
#include <stdexcept>
#include <torch/extension.h>

torch::Tensor cuda_oriented_components(torch::Tensor verts, torch::Tensor faces, float thr);

torch::Tensor cuda_voxel_fps(torch::Tensor vox, int count, int resolution);

torch::Tensor cuda_voxels_from_triangles(torch::Tensor tri, int grid_res, float extent);

torch::Tensor cuda_voxels_from_points(torch::Tensor pcd, int grid_res);

torch::Tensor cuda_dilate_coords(torch::Tensor coords, int batch_size, int dilate, int grid_res);

class MeshSimplificationTimeout : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

std::vector<torch::Tensor> cuda_simplify(torch::Tensor v, torch::Tensor f, int num_faces, int max_iters, double time_budget_seconds, bool multiwave_qem, int locked_vertices);

std::vector<torch::Tensor> cuda_fmc_forward(torch::Tensor vpos, torch::Tensor vsdf, torch::Tensor cube_vidx, float isovalue);

#endif
