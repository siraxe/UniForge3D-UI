

#include <mesh.h>
#include <bvh.h>
#include <cutil_math.h>

__global__ void build_oriented_edge_code_kernel(
    const int N_FACES,
    const int3* __restrict__ faces,
    int64_t* __restrict__ codes
) {

    const int gidx = global_idx();
    if(gidx >= N_FACES) return;

    const int3 f = faces[gidx];
    int fids[3] = {f.x, f.y, f.z};

    #pragma unroll
    for(size_t k = 0; k < 3; k++) {
        const int64_t i0 = static_cast<int64_t>(fids[k]);
        const int64_t i1 = static_cast<int64_t>(fids[(k + 1) % 3]);
        codes[gidx * 3 + k] = (i0 << 31) | i1;
    }

}

__global__ void build_oriented_face_graph(
    const int N_FACES,
    const int3* __restrict__ faces,
    const int N_VERTS,
    const float3* __restrict__ verts,
    const float thr,
    const int64_t* __restrict__ codes,
    const int32_t* __restrict__ code_map,
    int32_t* __restrict__ face_edges
) {

    const int gidx = global_idx();
    if(gidx >= N_FACES) return;

    const int3 f = faces[gidx];
    int fids[3] = {f.x, f.y, f.z};

    float3 v0 = verts[f.x], v1 = verts[f.y], v2 = verts[f.z];
    float3 nrm0 = normalize(cross(v1 - v0, v2 - v0));

    int ecnt = 0;
    #pragma unroll
    for(size_t k = 0; k < 3; k++) {

        const int64_t i0 = static_cast<int64_t>(fids[k]);
        const int64_t i1 = static_cast<int64_t>(fids[(k + 1) % 3]);

        const int64_t inverse_edge = (i1 << 31) | i0;

        int l = 0, r = 3 * N_FACES;
        while(r - l > 1){
            int m = (l + r) >> 1;
            if (codes[m] <= inverse_edge) l = m;
            else r = m;
        }
        // l is rightmost found
        for(int step = 0; step < 3; step++){
            if (l - step < 0) break;
            if (codes[l - step] != inverse_edge) break;
            int face_idx = code_map[l - step] / 3;

            const int3 ff = faces[face_idx];
            float3 nrm1 = normalize(cross(verts[ff.y] - verts[ff.x], verts[ff.z] - verts[ff.x]));
            if (acosf(fminf(fmaxf(dot(nrm0, nrm1), -1.0f + 1e-8f), 1.0f - 1e-8f)) > thr) continue;

            face_edges[gidx * 9 + ecnt++] = face_idx;
        }

    }

}


__global__ void merge_faces_kernel(
    const int N_FACES,
    const int32_t* __restrict__ face_edges,
    int32_t* __restrict__ label
){

    const int gidx = global_idx();
    if(gidx >= N_FACES) return;

    for(int eidx = 0; eidx < 9; eidx++){
        int face_idx = face_edges[gidx * 9 + eidx];
        if (face_idx < 0) break;
        dsu_union(gidx, face_idx, label);
    }

}

__global__ void dsu_compact_kernel(
    const int N,
    int32_t* __restrict__ dsu
) {

    const int gidx = global_idx();
    if (gidx >= N) return;

    dsu_find(gidx, dsu);

}

torch::Tensor cuda_oriented_components(torch::Tensor verts, torch::Tensor faces, const float thr) {

    const int threads = 256;
    auto device = faces.device();

    const int N_VERTS = verts.size(0), N_FACES = faces.size(0);
    auto edge_code = torch::empty({3 * N_FACES}, torch::TensorOptions().dtype(torch::kInt64).device(device));
    build_oriented_edge_code_kernel<<<(N_FACES + threads - 1) / threads, threads>>>(
        N_FACES,
        reinterpret_cast<int3*>(faces.data_ptr<int32_t>()),
        edge_code.data_ptr<int64_t>()
    );

    auto _edge_code = torch::sort(edge_code);
    edge_code = std::get<0>(_edge_code);
    auto edge_code_map = std::get<1>(_edge_code).to(torch::kInt32);

    auto face_edges = torch::full({N_FACES * 9}, -1, torch::TensorOptions().dtype(torch::kInt32).device(device));
    build_oriented_face_graph<<<(N_FACES + threads - 1) / threads, threads>>>(
        N_FACES,
        reinterpret_cast<int3*>(faces.data_ptr<int32_t>()),
        N_VERTS,
        reinterpret_cast<float3*>(verts.data_ptr<float>()),
        thr,
        edge_code.data_ptr<int64_t>(),
        edge_code_map.data_ptr<int32_t>(),
        face_edges.data_ptr<int32_t>()
    );

    auto face_label = torch::arange(0, N_FACES, torch::TensorOptions().dtype(torch::kInt32).device(device));
    merge_faces_kernel<<<(N_FACES + threads - 1) / threads, threads>>>(
        N_FACES,
        face_edges.data_ptr<int32_t>(),
        face_label.data_ptr<int32_t>()
    );
    dsu_compact_kernel<<<(N_FACES + threads - 1) / threads, threads>>>(N_FACES, face_label.data_ptr<int32_t>());


    return face_label;
}


__device__ bool tri_bbox_intersect(
    const float3 tri0, const float3 tri1, const float3 tri2,
    const float3 bb_min, const float3 bb_max
){

    const float3 tri_min = fminf(fminf(tri0, tri1), tri2), tri_max = fmaxf(fmaxf(tri0, tri1), tri2);
    if ((tri_min.x > bb_max.x || tri_max.x < bb_min.x) ||
        (tri_min.y > bb_max.y || tri_max.y < bb_min.y) ||
        (tri_min.z > bb_max.z || tri_max.z < bb_min.z)) return false;

    const float3 center = (bb_min + bb_max) / 2.0f;
    const float3 bb_half = bb_max - center;
    const float3 v0 = tri0 - center, v1 = tri1 - center, v2 = tri2 - center;

    float3 edges[3];
    edges[0] = v1 - v0;
    edges[1] = v2 - v1;
    edges[2] = v0 - v2;

    const float3 nrm = cross(edges[0], edges[1]);
    const float dist = fabsf(dot(nrm, v0));
    const float bb_radius = dot(bb_half, fabs(nrm));
    if(dist > bb_radius) return false;

    float3 axes[13];
    axes[0] = make_float3(1.0f, 0.0f, 0.0f);
    axes[1] = make_float3(0.0f, 1.0f, 0.0f);
    axes[2] = make_float3(0.0f, 0.0f, 1.0f);
    axes[3] = nrm;

    for(size_t i = 0; i < 3; i++){
        for(size_t j = 0; j < 3; j++){
            axes[4 + i * 3 + j] = cross(edges[i], axes[j]);
        }
    }

    for(size_t i = 0; i < 13; i++){
        if (length(axes[i]) < 1e-8f) continue;
        const float p0 = dot(v0, axes[i]), p1 = dot(v1, axes[i]), p2 = dot(v2, axes[i]);
        const float r = dot(bb_half, fabs(axes[i]));
        if (fminf(fminf(p0, p1), p2) > r || fmaxf(fmaxf(p0, p1), p2) < -r) return false;
    }

    return true;
}


__global__ void fill_voxels_from_points(
    const int n,
    const float *pcd,
    const int grid_res,
    bool *out
){

    const int gidx = global_idx();
    if (gidx >= n) return;

    const float3 p = make_float3(pcd[gidx * 3 + 0], pcd[gidx * 3 + 1], pcd[gidx * 3 + 2]);
    const int x = clamp(floorf(p.x * grid_res), 0.0f, (float) (grid_res - 1));
    const int y = clamp(floorf(p.y * grid_res), 0.0f, (float) (grid_res - 1));
    const int z = clamp(floorf(p.z * grid_res), 0.0f, (float) (grid_res - 1));

    const int64_t voxel_idx = static_cast<int64_t>(x) * grid_res * grid_res + y * grid_res + z; // maximum 1024 ^ 3
    out[voxel_idx] = true;
}

torch::Tensor cuda_voxels_from_points(torch::Tensor pcd, int grid_res){

    const int threads = 512;
    const int n = pcd.size(0);

    auto out = torch::zeros({grid_res, grid_res, grid_res}, torch::TensorOptions().dtype(torch::kBool).device(pcd.device()));
    fill_voxels_from_points<<<(n + threads - 1) / threads, threads>>>(
        n,
        pcd.data_ptr<float>(),
        grid_res,
        out.data_ptr<bool>()
    );

    return out;
}

__global__ void fill_voxels_from_triangles(
    const int n,
    const float *tri,
    const int grid_res,
    const float extent,
    bool *out
){

    const int gidx = global_idx();
    if (gidx >= n) return;

    const float3 tri0 = make_float3(tri[gidx * 3 * 3 + 0 * 3 + 0], tri[gidx * 3 * 3 + 0 * 3 + 1], tri[gidx * 3 * 3 + 0 * 3 + 2]);
    const float3 tri1 = make_float3(tri[gidx * 3 * 3 + 1 * 3 + 0], tri[gidx * 3 * 3 + 1 * 3 + 1], tri[gidx * 3 * 3 + 1 * 3 + 2]);
    const float3 tri2 = make_float3(tri[gidx * 3 * 3 + 2 * 3 + 0], tri[gidx * 3 * 3 + 2 * 3 + 1], tri[gidx * 3 * 3 + 2 * 3 + 2]);

    const float3 tri_min = fminf(tri0, fminf(tri1, tri2)) - extent;
    const int xmin = clamp(floorf(tri_min.x * grid_res), 0.0f, (float) (grid_res - 1));
    const int ymin = clamp(floorf(tri_min.y * grid_res), 0.0f, (float) (grid_res - 1));
    const int zmin = clamp(floorf(tri_min.z * grid_res), 0.0f, (float) (grid_res - 1));

    const float3 tri_max = fmaxf(tri0, fmaxf(tri1, tri2)) + extent;
    const int xmax = clamp(floorf(tri_max.x * grid_res), 0.0f, (float) (grid_res - 1));
    const int ymax = clamp(floorf(tri_max.y * grid_res), 0.0f, (float) (grid_res - 1));
    const int zmax = clamp(floorf(tri_max.z * grid_res), 0.0f, (float) (grid_res - 1));

    for(int x = xmin; x < xmax + 1; x++){
        for(int y = ymin; y < ymax + 1; y++){
            for (int z = zmin; z < zmax + 1; z++){

                const float voxel_size = 1.0f / (float) grid_res;
                const float3 bb_min = make_float3(((float) x) * voxel_size, ((float) y) * voxel_size, ((float) z) * voxel_size) - extent;
                const float3 bb_max = make_float3(((float) x + 1.0f) * voxel_size, ((float) y + 1.0f) * voxel_size, ((float) z + 1.0f) * voxel_size) + extent;

                if(tri_bbox_intersect(tri0, tri1, tri2, bb_min, bb_max)){
                    int64_t voxel_idx = static_cast<int64_t>(x) * grid_res * grid_res + y * grid_res + z;
                    out[voxel_idx] = true;
                }

            }
        }
    }

}


torch::Tensor cuda_voxels_from_triangles(torch::Tensor tri, int grid_res, float extent){
    const int threads = 512;
    const int n = tri.size(0);

    auto out = torch::zeros({grid_res, grid_res, grid_res}, torch::TensorOptions().dtype(torch::kBool).device(tri.device()));
    fill_voxels_from_triangles<<<(n + threads - 1) / threads, threads>>>(
        n,
        tri.data_ptr<float>(),
        grid_res,
        extent,
        out.data_ptr<bool>()
    );

    return out;
}

template<bool optimized, int DILATE>
__global__ void dilate_coords_kernel(
    const int n,
    const int batch_size,
    const int4* __restrict__ coords,
    const int dil,
    bool* __restrict__ vox,
    const int grid_res
) {

    const int gidx = global_idx();
    if (gidx >= n) return;

    const int4 coord = coords[gidx];

    const int bidx = coord.x;
    const int x = coord.y;
    const int y = coord.z;
    const int z = coord.w;

    if (optimized) {
        #pragma unroll
        for(int i = -DILATE; i < DILATE + 1; i++) {
            int xx = x + i;
            if (xx < 0 || xx >= grid_res) continue;
            #pragma unroll
            for(int j = -DILATE; j < DILATE + 1; j++){
                int yy = y + j;
                if (yy < 0 || yy >= grid_res) continue;
                #pragma unroll
                for (int k = -DILATE; k < DILATE + 1; k++){
                    int zz = z + k;
                    if (zz < 0 || zz >= grid_res) continue;
                    int64_t vox_idx = ((static_cast<int64_t>(bidx) * grid_res + xx) * grid_res + yy) * grid_res + zz;
                    vox[vox_idx] = true;
                }
            }
        }
    } else {
        for(int i = -dil; i < dil + 1; i++) {
            int xx = x + i;
            if (xx < 0 || xx >= grid_res) continue;
            for(int j = -dil; j < dil + 1; j++){
                int yy = y + j;
                if (yy < 0 || yy >= grid_res) continue;
                for (int k = -dil; k < dil + 1; k++){
                    int zz = z + k;
                    if (zz < 0 || zz >= grid_res) continue;
                    int64_t vox_idx = ((static_cast<int64_t>(bidx) * grid_res + xx) * grid_res + yy) * grid_res + zz;
                    vox[vox_idx] = true;
                }
            }
        }
    }


}

torch::Tensor cuda_dilate_coords(torch::Tensor coords, int batch_size, int dilate, int grid_res){

    const int threads = 512;
    const int n = coords.size(0);

    torch::Tensor vox = torch::zeros({batch_size, grid_res, grid_res, grid_res}, torch::TensorOptions().dtype(torch::kBool).device(coords.device()));

    if (dilate == 1){
        dilate_coords_kernel<true, 1><<<(n + threads - 1) / threads, threads>>>(
            n,
            batch_size,
            reinterpret_cast<int4*>(coords.data_ptr<int>()),
            dilate,
            vox.data_ptr<bool>(),
            grid_res
        );
    } else if (dilate == 2){
        dilate_coords_kernel<true, 2><<<(n + threads - 1) / threads, threads>>>(
            n,
            batch_size,
            reinterpret_cast<int4*>(coords.data_ptr<int>()),
            dilate,
            vox.data_ptr<bool>(),
            grid_res
        );
    } else if (dilate == 3){
        dilate_coords_kernel<true, 3><<<(n + threads - 1) / threads, threads>>>(
            n,
            batch_size,
            reinterpret_cast<int4*>(coords.data_ptr<int>()),\
            dilate,
            vox.data_ptr<bool>(),
            grid_res
        );
    } else if (dilate == 4){
        dilate_coords_kernel<true, 4><<<(n + threads - 1) / threads, threads>>>(
            n,
            batch_size,
            reinterpret_cast<int4*>(coords.data_ptr<int>()),
            dilate,
            vox.data_ptr<bool>(),
            grid_res
        );
    } else if (dilate == 5){
        dilate_coords_kernel<true, 5><<<(n + threads - 1) / threads, threads>>>(
            n,
            batch_size,
            reinterpret_cast<int4*>(coords.data_ptr<int>()),
            dilate,
            vox.data_ptr<bool>(),
            grid_res
        );
    } else {
        dilate_coords_kernel<false, 0><<<(n + threads - 1) / threads, threads>>>(
            n,
            batch_size,
            reinterpret_cast<int4*>(coords.data_ptr<int>()),
            dilate,
            vox.data_ptr<bool>(),
            grid_res
        );
    }


    return vox;
}
