
#include <torch/extension.h>
#include <mesh.h>

#include <cstdlib>
#include <cstring>

namespace py = pybind11;

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT(x) TORCH_CHECK(x.dtype() == torch::kFloat, #x " must be float")
#define CHECK_INT(x) TORCH_CHECK(x.dtype() == torch::kInt32, #x " must be int32")
#define CHECK_INT_OR_LONG(x) TORCH_CHECK(x.dtype() == torch::kInt32 || x.dtype() == torch::kInt64, #x " must be int32 or int64")
#define CHECK_INPUT_FLOAT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x); CHECK_FLOAT(x)
#define CHECK_INPUT_INT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x); CHECK_INT(x)
#define CHECK_INPUT_INT_OR_LONG(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x); CHECK_INT_OR_LONG(x)

torch::Tensor get_oriented_components(torch::Tensor verts, torch::Tensor faces, float thr) {
    CHECK_INPUT_INT(faces); CHECK_INPUT_FLOAT(verts);
    TORCH_CHECK(thr >= 0.0f && thr <= 3.141592653589794, "thr must be between 0.0 and pi");
    return cuda_oriented_components(verts, faces, thr);
}

torch::Tensor voxels_from_triangles(torch::Tensor tri, int grid_res, float extent){
    CHECK_INPUT_FLOAT(tri);
    return cuda_voxels_from_triangles(tri, grid_res, extent);
}

torch::Tensor voxels_from_points(torch::Tensor pcd, int grid_res){
    CHECK_INPUT_FLOAT(pcd);
    return cuda_voxels_from_points(pcd, grid_res);
}

torch::Tensor dilate_coords(torch::Tensor coords, int batch_size, int dilate, int grid_res){
    CHECK_INPUT_INT(coords);
    TORCH_CHECK(coords.dim() == 2 && coords.size(1) == 4, "coords must be 4 dimensional");
    return cuda_dilate_coords(coords, batch_size, dilate, grid_res);
}

std::vector<torch::Tensor> mesh_simplify(torch::Tensor v, torch::Tensor f, int num_faces, int max_iters, double time_budget_seconds, bool multiwave_qem, int locked_vertices){
    CHECK_INPUT_FLOAT(v); CHECK_INPUT_INT(f);
    TORCH_CHECK(locked_vertices >= 0 && locked_vertices <= v.size(0), "invalid locked vertex count");
    return cuda_simplify(v, f, num_faces, max_iters, time_budget_seconds, multiwave_qem, locked_vertices);
}

std::vector<torch::Tensor> fmc_forward(torch::Tensor vpos, torch::Tensor vsdf, torch::Tensor cube_vidx, float isovalue){

    CHECK_INPUT_FLOAT(vpos); CHECK_INPUT_FLOAT(vsdf); CHECK_INPUT_INT_OR_LONG(cube_vidx);
    TORCH_CHECK(vpos.dim() == 2 && vpos.size(1) == 3, "wrong vpos shape");
    TORCH_CHECK(vsdf.dim() == 1 && vpos.size(0) == vsdf.size(0), "vpos and vsdf shape does not match");
    TORCH_CHECK(cube_vidx.dim() == 2 && cube_vidx.size(1) == 8, "wrong cube vidx shape");

    if (cube_vidx.dtype() != torch::kInt64) {
        cube_vidx = cube_vidx.to(torch::kInt64).contiguous();
    }

    return cuda_fmc_forward(vpos, vsdf, cube_vidx, isovalue);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("get_oriented_components", &get_oriented_components, "get oriented components in mesh");
    m.def("voxel_fps", &cuda_voxel_fps, "Exact greedy farthest-point indices on a voxel lattice");
    m.def("voxels_from_triangles", &voxels_from_triangles, "get binary voxel grid from triangle mesh");
    m.def("voxels_from_points", &voxels_from_points, "get binary voxel grid from point cloud");
    m.def("dilate_coords", &dilate_coords, "add shift to non zero coords");
    py::register_exception<MeshSimplificationTimeout>(m, "MeshSimplificationTimeout", PyExc_TimeoutError);
    m.def("simplify", &mesh_simplify, "apply quadric edge collapse for manifold mesh",
          py::arg("v"), py::arg("f"), py::arg("num_faces"), py::arg("max_iters"), py::arg("time_budget_seconds") = -1.0,
          py::arg("multiwave_qem") = true, py::arg("locked_vertices") = 0);
    m.def("fmc_forward", &fmc_forward, "flexible marching cubes forward");
}
