#ifndef LIBSPARSE_PCD_ATTN_H
#define LIBSPARSE_PCD_ATTN_H

#include <torch/extension.h>

#include <bvh.h>

// Read-only, single-object BVH for the FMC boundary-tie fallback.
class CornerSupportTree {
  public:
    explicit CornerSupportTree(torch::Tensor normalized_points);
    void mark(torch::Tensor queries, torch::Tensor used, float radius) const;

  private:
    bvh tree;
    cudaStream_t stream;
};

// Internal attention search that can emit descending IDs in the traversal warp.
std::vector<torch::Tensor> cuda_pcd_knn(torch::Tensor keypoints, torch::Tensor points, int K, float radius,
                                        bool sort_ids = false);

torch::Tensor cuda_pcd_attn_fwd(torch::Tensor keypoints, torch::Tensor key_feat, torch::Tensor points,
                                torch::Tensor point_kfeat, torch::Tensor point_vfeat, torch::Tensor weights,
                                int k, float radius, float coord_scale, float rel_clamp);

#endif
