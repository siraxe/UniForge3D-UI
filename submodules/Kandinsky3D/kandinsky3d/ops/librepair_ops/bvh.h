#ifndef LIBREPAIR_BVH_H
#define LIBREPAIR_BVH_H

#include <cuda_runtime.h>
#include <ATen/ATen.h>

struct BVH {
    at::Tensor nodes;
    at::Tensor ranges;
    at::Tensor bbox;
    at::Tensor points;
    at::Tensor orig_idx;

    BVH(
        at::Tensor nodes,
        at::Tensor ranges,
        at::Tensor bbox,
        at::Tensor points,
        at::Tensor orig_idx
    ) : nodes(nodes), ranges(ranges), bbox(bbox), points(points), orig_idx(orig_idx) {}
};

BVH build_tri_bvh(at::Tensor triangles, cudaStream_t stream);

#endif
