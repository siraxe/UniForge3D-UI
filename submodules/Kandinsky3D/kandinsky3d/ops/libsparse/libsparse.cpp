#include <torch/extension.h>
#include "pcd_attn.h"
namespace py = pybind11;

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT(x) TORCH_CHECK(x.dtype() == torch::kFloat, #x " must be float")
#define CHECK_INPUT_FLOAT(x)                                                                                 \
    CHECK_CUDA(x);                                                                                           \
    CHECK_CONTIGUOUS(x);                                                                                     \
    CHECK_FLOAT(x)

std::vector<torch::Tensor> pcd_knn(torch::Tensor keypoints, torch::Tensor points, int K, float radius) {
    CHECK_INPUT_FLOAT(keypoints);
    CHECK_INPUT_FLOAT(points);
    TORCH_CHECK(keypoints.dim() == 2 && keypoints.size(1) == 3 && points.dim() == 2 && points.size(1) == 3,
                "expected [M,3] queries and [N,3] points");
    TORCH_CHECK(K >= 1 && K <= 32, "pcd_knn requires 1 to 32 neighbors");
    TORCH_CHECK(radius >= 0.0 && radius <= 1.733, "radius must be between 0.0 and sqrt(3)");

    return cuda_pcd_knn(keypoints, points, K, radius);
}

torch::Tensor pcd_attn(torch::Tensor keypoints, torch::Tensor key_feat, torch::Tensor points,
                       torch::Tensor point_kfeat, torch::Tensor point_vfeat, torch::Tensor weights, int k,
                       float radius, float coord_scale, float rel_clamp) {
    for (const auto &t : {keypoints, key_feat, points, point_kfeat, point_vfeat, weights}) {
        CHECK_INPUT_FLOAT(t);
        TORCH_CHECK(t.device() == keypoints.device(), "pcd_attn tensors must share a CUDA device");
    }
    TORCH_CHECK(keypoints.dim() == 2 && keypoints.size(1) == 3 && points.dim() == 2 && points.size(1) == 3,
                "expected [M,3] queries and [N,3] points");
    TORCH_CHECK(key_feat.sizes() == at::IntArrayRef({keypoints.size(0), 96}) &&
                    point_kfeat.sizes() == at::IntArrayRef({points.size(0), 96}) &&
                    point_vfeat.sizes() == point_kfeat.sizes(),
                "expected 96 channels per query, key and value");
    TORCH_CHECK(weights.sizes() == at::IntArrayRef({4, 3, 39, 24}), "expected weights [4,3,39,24]");
    TORCH_CHECK(k >= 1 && k <= 32, "pcd_attn requires 1 to 32 neighbors");
    TORCH_CHECK(radius >= 0.f && radius <= 1.733f, "invalid pcd_attn search radius");
    return cuda_pcd_attn_fwd(keypoints, key_feat, points, point_kfeat, point_vfeat, weights, k, radius,
                             coord_scale, rel_clamp);
}

std::vector<at::Tensor> lattice_index(at::Tensor, at::Tensor, double, double);
at::Tensor lattice_attention(at::Tensor, at::Tensor, at::Tensor, at::Tensor, int, at::Tensor, at::Tensor,
                             at::Tensor, at::Tensor, at::Tensor);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_lattice_index", &lattice_index);
    m.def("_lattice_attention", &lattice_attention);
    py::class_<CornerSupportTree>(m, "_CornerSupportTree")
        .def(py::init<torch::Tensor>())
        .def("mark", &CornerSupportTree::mark);
    m.def("pcd_knn", &pcd_knn, "point cloud K nearest neighbours");
    m.def("pcd_attn", &pcd_attn, "Four-head point cloud attention");
}
