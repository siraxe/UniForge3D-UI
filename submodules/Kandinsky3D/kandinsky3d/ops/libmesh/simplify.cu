

#include <cutil_math.h>
#include <mesh.h>
#include <chrono>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

using namespace torch::indexing;

// Source and item are nonnegative int32 indices. Unsigned halves preserve their sort order.
constexpr int area_lanes = 4;

__device__ __forceinline__ int64_t adjacency_key(int64_t source, int64_t item) {
    return (source << 32) | item;
}

__device__ __forceinline__ int adjacency_source(int64_t key) {
    return static_cast<int>(key >> 32);
}

__device__ __forceinline__ int adjacency_item(int64_t key) {
    return static_cast<uint32_t>(key);
}

__device__ void add_quadric(double* quadric, const double3 &n, const double d){
    quadric[0 * 3 + 0] += n.x * n.x, quadric[0 * 3 + 1] += n.x * n.y, quadric[0 * 3 + 2] += n.x * n.z;
    quadric[1 * 3 + 0] += n.y * n.x, quadric[1 * 3 + 1] += n.y * n.y, quadric[1 * 3 + 2] += n.y * n.z;
    quadric[2 * 3 + 0] += n.z * n.x, quadric[2 * 3 + 1] += n.z * n.y, quadric[2 * 3 + 2] += n.z * n.z;
    quadric[3 * 3 + 0] += d * n.x, quadric[3 * 3 + 1] += d * n.y, quadric[3 * 3 + 2] += d * n.z;
    quadric[3 * 3 + 3 + 0] += d * d;
}

__device__ float edge_cost(const double* quadric, const float3 v){
    double cost = quadric[12];
    cost += 2 * (v.x * quadric[9] + v.y * quadric[10] + v.z * quadric[11]);
    cost += v.x * quadric[3 * 0 + 0] * v.x + v.x * quadric[3 * 0 + 1] * v.y + v.x * quadric[3 * 0 + 2] * v.z;
    cost += v.y * quadric[3 * 1 + 0] * v.x + v.y * quadric[3 * 1 + 1] * v.y + v.y * quadric[3 * 1 + 2] * v.z;
    cost += v.z * quadric[3 * 2 + 0] * v.x + v.z * quadric[3 * 2 + 1] * v.y + v.z * quadric[3 * 2 + 2] * v.z;
    return (float) cost;
}


__device__ float3 chols(const double* quadric){

    double det = dot(cross(
        make_double3(quadric[0], quadric[1], quadric[2]),
        make_double3(quadric[3], quadric[4], quadric[5])),
        make_double3(quadric[6], quadric[7], quadric[8])
    );
    if (fabs(det) < 1e-4) return make_float3(-8.0f, -8.0f, -8.0f);

    const int n = 3;
    double L[n * n];
    for (size_t i = 0; i < n; i++)
    {
        for (size_t j = i; j < n; j++)
        {
            double sum = quadric[i * n + j];
            for(size_t k = 0; k < i; k++) sum -= L[i * n + k] * L[j * n + k];
            if (i == j){
                if (sum <= 1e-6) return make_float3(-8.0f, -8.0f, -8.0f); // non psd matrix return middle pos
                L[i * n + i] = sqrt(sum);
            } else {
                L[j * n + i] = sum / L[i * n + i];
            }
        }
    }


    // Ly = -q2
    double y[3];
    for (size_t i = 0; i < n; i++)
    {
        double sum = -quadric[3 * 3 + i]; // -q2
        for (size_t k = 0; k < i; k++) sum -= L[i * n + k] * y[k];
        y[i] = sum / L[i * n + i];
    }

    // L^Tx = y
    double x[3];
    for(int i = n - 1; i >= 0; i--){
        double sum = y[i];
        for(int k = i + 1; k < n; k++) sum -= L[k * n + i] * x[k];
        x[i] = sum / L[i * n + i];
    }


    return make_float3((float) x[0], (float) x[1], (float) x[2]);
}

__device__ __forceinline__ float4 normal_and_area(const float3* pts, int a, int b, int c) {
    float3 d0 = pts[b] - pts[a], d1 = pts[c] - pts[a];
    float3 n = normalize(cross(normalize(d0), normalize(d1)));
    return make_float4(n.x, n.y, n.z, length(cross(d0, d1)));
}
__global__ void setup_faces(const int n_faces, const int* faces, const float* vertices,
                            int64_t* codes, int64_t* fcodes, float4* face_geometry) {
    const int gidx = global_idx();
    if (gidx >= n_faces) return;

    int v[3];
    #pragma unroll
    for(int k = 0; k < 3; k++) v[k] = faces[3 * gidx + k];

    face_geometry[gidx] = normal_and_area(reinterpret_cast<const float3*>(vertices), v[0], v[1], v[2]);

    // MAKE EDGE CODES
    #pragma unroll
    for (size_t k = 0; k < 3; k++)
    {
        codes[gidx * 6 + k * 2 + 0] = adjacency_key(v[k], v[(k + 1) % 3]);
        codes[gidx * 6 + k * 2 + 1] = adjacency_key(v[(k + 1) % 3], v[k]);

    }

    // MAKE FACE CODES
    #pragma unroll
    for (size_t k = 0; k < 3; k++)
    {
        fcodes[3 * gidx + k] = adjacency_key(v[k], gidx);
    }
}

__global__ void setup_ranges(
    const int n_vertices,
    const int n_edges,
    const int64_t *codes,
    int *vrange,
    const int n_faces,
    const int64_t *fcodes,
    int *frange,
    const int3* faces,
    const float3* vertices,
    double* quadrics
){
    const int gidx = global_idx();
    if(gidx >= n_vertices) return;

    // find left and right bound in edges
    int l = -1, r = n_edges, right_bound = n_edges;
    while(r - l > 1){
        int m = (r + l) >> 1;
        int v = adjacency_source(codes[m]);
        if (v < gidx) l = m;
        else if (v == gidx) r = m;
        else r = right_bound = m;
    }
    // For an isolated vertex the inclusive upper bound must stay below the lower bound.
    vrange[2 * gidx + 0] = l + 1;

    r = right_bound;
    while(r - l > 1){
        int m = (r + l) >> 1;
        int v = adjacency_source(codes[m]);
        if (v <= gidx) l = m;
        else r = m;
    }
    vrange[2 * gidx + 1] = l;

    // find left and right bound in faces
    l = -1, r = 3 * n_faces, right_bound = 3 * n_faces;
    while(r - l > 1){
        int m = (r + l) >> 1;
        int v = adjacency_source(fcodes[m]);
        if (v < gidx) l = m;
        else if (v == gidx) r = m;
        else r = right_bound = m;
    }
    frange[2 * gidx + 0] = l + 1;

    r = right_bound;
    while(r - l > 1){
        int m = (r + l) >> 1;
        if(adjacency_source(fcodes[m]) <= gidx) l = m;
        else r = m;
    }
    frange[2 * gidx + 1] = l;

    // Sum incident planes in face order. Each vertex writes its quadric once.
    double quadric[13] = {};
    for (int j = frange[2 * gidx]; j <= l; ++j) {
        const int3 face = faces[adjacency_item(fcodes[j])];
        const float3 a = vertices[face.x], b = vertices[face.y], c = vertices[face.z];
        const double3 v0 = make_double3(a.x, a.y, a.z);
        const double3 v1 = make_double3(b.x, b.y, b.z);
        const double3 v2 = make_double3(c.x, c.y, c.z);
        const double3 n = normalize(cross(v1 - v0, v2 - v0));
        add_quadric(quadric, n, -dot(n, (v0 + v1 + v2) / 3.0f));
    }
    #pragma unroll
    for (int i = 0; i < 13; ++i) quadrics[gidx * 13 + i] = quadric[i];
}

__global__ void calculate_costs(const int n_edges, const int64_t* codes, const int n_vertices,
                                const float* vertices, const double* quadrics, const int n_faces,
                                const int* frange, const int64_t* fcodes, float* costs, float* poses,
                                const int* offsets, const int* current_ranges, const float* old_costs,
                                const float* old_poses) {
    const int gidx = global_idx();
    if(gidx >= n_edges) return;

    const int64_t code = codes[gidx];
    const int i0 = adjacency_source(code);
    const int i1 = adjacency_item(code);

    // select_edges rejects the reverse direction before any position is read.
    if (i0 >= i1) return;

    if (offsets && offsets[i0] >= 0 && offsets[i1] >= 0) {
        int previous = offsets[i0] + (gidx - current_ranges[2 * i0]);
        costs[gidx] = old_costs[previous];
        reinterpret_cast<float3*>(poses)[gidx] = reinterpret_cast<const float3*>(old_poses)[previous];
        return;
    }
    const float3 v0 = make_float3(vertices[3 * i0 + 0], vertices[3 * i0 + 1], vertices[3 * i0 + 2]);
    const float3 v1 = make_float3(vertices[3 * i1 + 0], vertices[3 * i1 + 1], vertices[3 * i1 + 2]);

    double quadric[13];
    #pragma unroll
    for (size_t i = 0; i < 13; i++)
    {
        quadric[i] = quadrics[i0 * 13 + i] + quadrics[i1 * 13 + i];
    }

    // we need to solve q1 @ v = -q2 where q1 is symmetric/psd
    float3 v = chols(quadric); float cost;
    if (length(v - make_float3(-8.0f, -8.0f, -8.0f)) < FLT_EPSILON) {
        float c0 = edge_cost(quadric, v0), c1 = edge_cost(quadric, v1), cmid = edge_cost(quadric, (v0 + v1) / 2.0f);
        if (c0 < c1 && c0 < cmid) {
            v = v0; cost = c0;
        } else if (c1 < c0 && c1 < cmid){
            v = v1; cost = c1;
        } else {
            v = (v0 + v1) / 2.0f; cost = cmid;
        }
    } else cost = edge_cost(quadric, v);

    poses[3 * gidx + 0] = v.x;
    poses[3 * gidx + 1] = v.y;
    poses[3 * gidx + 2] = v.z;

    int start0 = frange[2 * i0 + 0], end0 = frange[2 * i0 + 1];
    int start1 = frange[2 * i1 + 0], end1 = frange[2 * i1 + 1];
    int f1 = start1, intersections = 0;
    for(int f0 = start0; f0 <= end0; f0++){
        int a = adjacency_item(fcodes[f0]);
        int b = adjacency_item(fcodes[f1]);
        while(b < a && f1 < end1) b = adjacency_item(fcodes[++f1]);
        if(a == b) intersections++;
    }
    int valence = (end0 - start0 + 1) + (end1 - start1 + 1) - intersections;
    cost = cost * (abs(valence - 6) + 1);

    costs[gidx] = cost;
}

__global__ void select_edges(const int n_edges, const int64_t* codes, const float* costs, const float* poses,
                             bool* selected, const int n_vertices, const float* vertices, const int* vrange,
                             const int* frange, const int64_t* fcodes, const int n_faces, const int* faces,
                             const int* offsets, const bool* old_mask, const float4* face_geometry, int locked_vertices) {

    const int gidx = global_idx();
    if(gidx >= n_edges) return;

    const int64_t code = codes[gidx];
    const int i0 = adjacency_source(code);
    const int i1 = adjacency_item(code);

    // Compaction keeps survivor order, so the shared boundary stays in this prefix.
    bool select = i0 < i1 && i0 >= locked_vertices;
    if (!select) {
        selected[gidx] = false;
        return;
    }

    if (offsets && offsets[i0] >= 0 && offsets[i1] >= 0) {
        selected[gidx] = old_mask[offsets[i0] + (gidx - vrange[2 * i0])];
        return;
    }
    // CHECK INTERSECTION OF TWO NEIGHBOURHOODS
    int vstart0 = vrange[i0 * 2 + 0], vend0 = vrange[i0 * 2 + 1];
    int vstart1 = vrange[i1 * 2 + 0], vend1 = vrange[i1 * 2 + 1];

    int v_intersections = 0;
    for (int e0 = vstart0, e1 = vstart1; e0 <= vend0 && e1 <= vend1 && select; e0++){
        int u0 = adjacency_item(codes[e0]);
        int u1 = adjacency_item(codes[e1]);
        while(u1 < u0 && e1 < vend1) u1 = adjacency_item(codes[++e1]);
        if (u0 == u1) v_intersections++;
    }
    if (v_intersections != 2) select = false;

    int fstart0 = frange[2 * i0 + 0], fend0 = frange[2 * i0 + 1];
    int fstart1 = frange[2 * i1 + 0], fend1 = frange[2 * i1 + 1];

    for (int vnum = 0; vnum < 2; vnum++){

        int vidx, start, end;
        if(vnum == 0){
            vidx = i0; start = fstart0; end = fend0;
        } else{
            vidx = i1; start = fstart1; end = fend1;
        }

        for(int ff = start; ff <= end && select; ff++) {

            int fidx = adjacency_item(fcodes[ff]);

            int v[3]; float3 vpos[3];
            for (size_t k = 0; k < 3; k++) {
                v[k] = faces[3 * fidx + k];
                vpos[k] = make_float3(vertices[v[k] * 3 + 0], vertices[v[k] * 3 + 1], vertices[v[k] * 3 + 2]);
            }

            bool has0 = (v[0] == i0) || (v[1] == i0) || (v[2] == i0);
            bool has1 = (v[0] == i1) || (v[1] == i1) || (v[2] == i1);
            if(has0 && has1) continue;

            const float4 original = face_geometry[fidx];
            const float3 ncurr = make_float3(original.x, original.y, original.z);
            const float acurr = original.w;

            for (size_t k = 0; k < 3; k++){
                if (v[k] != vidx) continue;
                vpos[k] = make_float3(poses[gidx * 3 + 0], poses[gidx * 3 + 1], poses[gidx * 3 + 2]);
            }
            float3 d0 = normalize(vpos[1] - vpos[0]), d1 = normalize(vpos[2] - vpos[0]);
            float3 nnext = normalize(cross(d0, d1));
            float anext = length(cross(vpos[1] - vpos[0], vpos[2] - vpos[0]));

            if (dot(ncurr, nnext) < 0.95f) select = false; // Limit normal rotation per collapse.
            if (anext < acurr * 1e-3f) select = false; // degenerate area
            if (fabs(dot(d0, d1)) > 0.999f) select = false; // degenerate angle
        }
    }

    selected[gidx] = select;
}

__global__ void select_areas(
    const int n_selected,
    const int64_t *selected_edges,
    const int n_edges,
    const int64_t *codes,
    const float *costs,
    int64_t *marks,
    const int n_vertices,
    const int *vrange
) {

    const int gidx = blockIdx.x * (blockDim.x / area_lanes) + threadIdx.x / area_lanes;
    const int lane = threadIdx.x % area_lanes;
    if(gidx >= n_selected) return;

    const int eidx = selected_edges[gidx];
    const float edge_cost = costs[eidx];

    const uint64_t mark = (((uint64_t) __float_as_uint(edge_cost)) << 32u) | ((uint64_t) eidx);

    const int64_t code = codes[eidx];
    const int i0 = adjacency_source(code);
    const int i1 = adjacency_item(code);

    int vstart0 = vrange[i0 * 2 + 0], vend0 = vrange[i0 * 2 + 1];
    int vstart1 = vrange[i1 * 2 + 0], vend1 = vrange[i1 * 2 + 1];

    for (int vnum = 0; vnum < 2; vnum++){

        int start, end;
        if(vnum == 0){
            start = vstart0; end = vend0;
        } else{
            start = vstart1; end = vend1;
        }

        for(int ee = start + lane; ee <= end; ee += area_lanes){
            int vidx = adjacency_item(codes[ee]);

            if(!signbit(edge_cost)){
                atomicMin((long long int*) (marks + vidx), (long long int) mark);
            }else{
                atomicMax((unsigned long long int*) (marks + vidx), (unsigned long long int) mark);
            }

        }
    }

}



// A candidate reserves both endpoint neighborhoods. On dense rounds, reduce
// to one offer per endpoint first, then gather through symmetric adjacency.
__global__ void vote_endpoints(
    int n_selected, const int64_t* selected_edges, const int64_t* codes,
    const float* costs, int n_vertices, unsigned long long* votes
) {
    const int idx = global_idx();
    if (idx >= n_selected) return;
    const int edge = selected_edges[idx];
    const uint64_t mark = (uint64_t(__float_as_uint(costs[edge])) << 32) | uint32_t(edge);
    // select_areas orders negative marks by decreasing bits, including the
    // edge ID on a tie, and nonnegative marks by increasing bits.
    constexpr uint64_t sign = uint64_t{1} << 63;
    const unsigned long long key = (mark & sign) ? ~mark : (mark ^ sign);
    const int64_t code = codes[edge];
    atomicMin(votes + adjacency_source(code), key);
    atomicMin(votes + adjacency_item(code), key);
}

__global__ void gather_votes(
    int n_vertices, const int* vrange, const int64_t* codes,
    const unsigned long long* votes, int64_t* marks
) {
    const int vertex = global_idx();
    if (vertex >= n_vertices) return;
    unsigned long long best = ~0ULL;
    for (int j = vrange[2 * vertex]; j <= vrange[2 * vertex + 1]; ++j) {
        best = min(best, votes[adjacency_item(codes[j])]);
    }
    constexpr uint64_t sign = uint64_t{1} << 63;
    marks[vertex] = (best & sign) ? (best ^ sign) : ~best;
}

__global__ void find_min_edges(
    const int n_selected,
    const int64_t *selected_edges,
    const int n_edges,
    const int64_t *codes,
    const int64_t *marks,
    bool *local_minima,
    const int n_vertices,
    const int *vrange
) {
    const int gidx = global_idx();
    if(gidx >= n_selected) return;

    const int eidx = selected_edges[gidx];

    const int64_t code = codes[eidx];
    const int i0 = adjacency_source(code);
    const int i1 = adjacency_item(code);

    bool is_minima = true;
    for (int vnum = 0; vnum < 2; vnum++){

        int start, end;
        if(vnum == 0){
            start = vrange[i0 * 2 + 0]; end = vrange[i0 * 2 + 1];
        } else{
            start = vrange[i1 * 2 + 0]; end = vrange[i1 * 2 + 1];
        }

        for(int ee = start; ee <= end && is_minima; ee++){
            int vidx = adjacency_item(codes[ee]);
            int min_edge = marks[vidx] & 0x7FFFFFFF;
            if (min_edge != eidx) is_minima = false;
        }
    }

    local_minima[gidx] = is_minima;

}

// A later wave may propose an edge only if both one-rings are still free.
template<bool Reserve>
__global__ void check_reserved_rings(
    int count, const int64_t* edges, const int64_t* codes, const int* vrange,
    int n_vertices, int* reserved, bool* available
) {
    const int i = global_idx();
    if (i >= count) return;
    const auto code = codes[edges[i]];
    for (int end = 0; end < 2; ++end) {
        const int v = end ? adjacency_item(code) : adjacency_source(code);
        for (int j = vrange[2 * v]; j <= vrange[2 * v + 1]; ++j) {
            const int neighbor = adjacency_item(codes[j]);
            if constexpr (Reserve) {
                atomicExch(reserved + neighbor, 1);
            } else if (reserved[neighbor]) {
                available[i] = false;
                return;
            }
        }
    }
    if constexpr (!Reserve) available[i] = true;
}

__global__ void collapse_edges(const int n_selected, const int64_t* selected_edges, const int n_edges,
                               const int64_t* codes, const float* poses, bool* valid_edges, const int n_faces,
                               const int64_t* fcodes, bool* valid_faces, const int n_vertices,
                               const int* vrange, const int* frange, int* vlink, int* blink, float* vertices,
                               double* quadrics, int* merged_vertices, int* dirty) {
    const int gidx = global_idx();
    if (gidx >= n_selected) return;
    const int edge_idx = selected_edges[gidx];


    const int64_t code = codes[edge_idx];
    const int i0 = adjacency_source(code);
    const int i1 = adjacency_item(code);

    // A collapse can change the normal or neighbor list of either incident one-ring.
    if (dirty) {
        for (int k = 0; k < 2; ++k) {
            int endpoint = k ? i1 : i0;
            atomicExch(dirty + endpoint, 1);
            for (int e = vrange[2 * endpoint]; e <= vrange[2 * endpoint + 1]; ++e)
                atomicExch(dirty + adjacency_item(codes[e]), 1);
        }
    }
    // make link for all structures
    vlink[i1] = i0;
    blink[i0] = i1;
    merged_vertices[gidx] = i0;


    // update pos and vertex quadric
    #pragma unroll
    for (size_t k = 0; k < 3; k++)
    {
        vertices[3 * i0 + k] = poses[3 * edge_idx + k];
    }

    #pragma unroll
    for (size_t i = 0; i < 13; i++)
    {
        quadrics[i0 * 13 + i] = quadrics[i0 * 13 + i] + quadrics[i1 * 13 + i];
    }


    // invalidate forward edge/backward edge/neighbour edges
    // i.e all edges that will merged after edge collapse
    // acutally only the merged edge and two edges that points to i1 from two intersection points
    int vstart0 = vrange[i1 * 2 + 0], vend0 = vrange[i1 * 2 + 1];
    int intersections = 0;
    for(int e0 = vstart0; e0 <= vend0; e0++){
        int u = adjacency_item(codes[e0]);
        int vstart1 = vrange[u * 2 + 0], vend1 = vrange[u * 2 + 1];
        bool touched = (u == i0);
        for (int e1 = vstart1; e1 <= vend1; e1++) {
            int v = adjacency_item(codes[e1]);
            if(touched && (v == i1)){
                intersections++;
                valid_edges[e0] = false;
                valid_edges[e1] = false;
                break;
            }
            if(v == i0) {
                touched = true;
            }
        }
    }

    // invalidate merged faces actually only 2 faces that left right of merged edge
    int fstart0 = frange[2 * i0 + 0], fend0 = frange[2 * i0 + 1];
    int fstart1 = frange[2 * i1 + 0], fend1 = frange[2 * i1 + 1];
    intersections = 0;

    for(int f0 = fstart0, f1 = fstart1; f0 <= fend0 && f1 <= fend1; f0++){

        int a = adjacency_item(fcodes[f0]);
        int b = adjacency_item(fcodes[f1]);

        while(b < a && f1 < fend1) b = adjacency_item(fcodes[++f1]);

        if(a == b){
            valid_faces[a] = false;
            intersections++;
        }

    }
}

__global__ void emit_kept_vertices(
    int n_vertices, const int* links, const int* ranks, int64_t* selected_vertices
) {
    const int vertex = global_idx();
    if (vertex < n_vertices && links[vertex] < 0) {
        selected_vertices[ranks[vertex] - 1] = vertex;
    }
}

__global__ void compact_faces(int n_faces, int* faces, const bool* valid, const int* face_ranks,
                              const int* links, const int* vertex_ranks, int* output, const float3* vertices,
                              const int* back, const float4* old_geometry, float4* new_geometry) {
    const int face = global_idx();
    if (face >= n_faces || !valid[face]) return;
    const int dst = face_ranks[face] - 1;
    int idx[3];
    bool changed = false;
    for (int k = 0; k < 3; ++k) {
        int vertex = faces[3 * face + k];
        while (links[vertex] >= 0) vertex = links[vertex];
        idx[k] = vertex;
        changed |= back[vertex] >= 0;
        const int mapped = vertex_ranks[vertex] - 1;
        faces[3 * face + k] = mapped;
        output[3 * dst + k] = mapped;
    }
    new_geometry[dst] = changed ? normal_and_area(vertices, idx[0], idx[1], idx[2]) : old_geometry[face];
}

__global__ void calculate_sizes(const int n_vertices, const int* vertex_ranks, const int* vrange,
                                const int* vlink, const bool* valid_edges, int64_t* codes, int* valid_size,
                                int* vsize, const int n_faces, const int* frange, const bool* valid_faces,
                                int64_t* fcodes, int* valid_fsize, int* fsize, const int* dirty,
                                int* offsets) {
    const int gidx = global_idx();
    if (gidx >= n_vertices) return;

    int target_idx = gidx;
    while(vlink[target_idx] >= 0) target_idx = vlink[target_idx];
    target_idx = (vertex_ranks[target_idx] - 1);

    if (dirty) {
        if (vlink[gidx] < 0)
            offsets[target_idx] = dirty[gidx] ? -1 : vrange[2 * gidx];
        if (!dirty[gidx]) {
            int edges = vrange[2 * gidx + 1] - vrange[2 * gidx] + 1;
            int faces = frange[2 * gidx + 1] - frange[2 * gidx] + 1;
            valid_size[gidx] = vsize[target_idx] = edges;
            valid_fsize[gidx] = fsize[target_idx] = faces;
            return;
        }
    }
    // count all edges marked as invalid and put them on top of the list
    int vstart = vrange[2 * gidx + 0], vend = vrange[2 * gidx + 1];
    int v_valid = 0;
    for(int e = vstart; e <= vend; e++){

        bool is_valid = valid_edges[e];
        v_valid += is_valid;
        if(!is_valid) {
            codes[e] = (int64_t) 0x7FFFFFFFFFFFFFFF;
            continue;
        }

        int64_t curr_code = codes[e];
        int64_t u = adjacency_source(curr_code), v = adjacency_item(curr_code);
        while(vlink[v] >= 0) v = vlink[v];

        curr_code = adjacency_key(u, v);
        int prev_idx = e - 1;
        while(prev_idx >= vstart){
            int64_t prev_code = codes[prev_idx];
            if (prev_code > curr_code){
                codes[prev_idx + 1] = prev_code;
                prev_idx--;
            } else break;
        }
        codes[prev_idx + 1] = curr_code;

    }


    valid_size[gidx] = v_valid;
    atomicAdd(vsize + target_idx, v_valid);

     // count all faces marked as invalid and put them on top of the list
    int fstart = frange[2 * gidx + 0], fend = frange[2 * gidx + 1];
    int f_valid = 0;
    for(int fidx = fstart; fidx <= fend; fidx++){

        int f = adjacency_item(fcodes[fidx]);

        bool is_valid = valid_faces[f];
        f_valid += is_valid;
        if(!is_valid) {
            fcodes[fidx] = (int64_t) 0x7FFFFFFFFFFFFFFF;
            continue;
        }

        int64_t curr_code = adjacency_key(gidx, f);
        int prev_idx = fidx - 1;
        while(prev_idx >= fstart){
            int64_t prev_code = fcodes[prev_idx];
            if (prev_code > curr_code){
                fcodes[prev_idx + 1] = prev_code;
                prev_idx--;
            } else break;
        }
        fcodes[prev_idx + 1] = curr_code;
    }

    valid_fsize[gidx] = f_valid;
    atomicAdd(fsize + target_idx, f_valid);
}

__global__ void calculate_duplicates(
    const int n_merged,
    const int* merged_vertices,
    const int n_vertices,
    const int* vertex_ranks,
    const int *vrange,
    const int *blink,
    int64_t *codes,
    int *valid_size,
    int *vsize
){
    const int gidx = global_idx();
    if (gidx >= n_merged) return;

    const int vidx = merged_vertices[gidx];
    const int merge_idx = blink[vidx];

    int start0 = vrange[2 * vidx + 0];
    int end0 = start0 + valid_size[vidx] - 1;

    int start1 = vrange[2 * merge_idx + 0];
    int end1 = start1 + valid_size[merge_idx] - 1;

    for(int e0 = start0, e1 = start1; e0 <= end0 && e1 <= end1;){
        int u = adjacency_item(codes[e0]);
        int v = adjacency_item(codes[e1]);
        if(u == v){
            int next_idx = e1 + 1;
            while(next_idx <= end1){
                codes[next_idx - 1] = codes[next_idx];
                next_idx++;
            }
            end1--;
        } else if(v < u){
            e1++;
        } else {
            e0++;
        }

    }

    valid_size[merge_idx] = end1 - start1 + 1;
    vsize[(vertex_ranks[vidx] - 1)]  = (end0 - start0 + 1) + (end1 - start1 + 1);
}

template <int W>
__global__ void merge_edges(const int n_selected_vertices, const int64_t* selected_vertices,
                            const int n_vertices, const int* vertex_ranks, const int* vlink, const int* blink,
                            const int* vrange, const int* valid_size, const int* vsize, int* selected_vrange,
                            const int64_t* codes, int64_t* selected_codes, const int n_selected_faces,
                            const int* face_ranks, const int n_faces, const int* valid_fsize,
                            const int* fsize, const int* frange, const int64_t* fcodes, int* selected_frange,
                            int64_t* selected_fcodes) {
    const int gidx = global_idx() / W, lane = threadIdx.x % W;
    if (gidx >= n_selected_vertices) return;

    const int vidx = selected_vertices[gidx];

    const int merge_idx = blink[vidx];

    if (merge_idx >= 0 && lane)
        return;
    int target_start = gidx > 0 ? vsize[gidx - 1] : 0;
    int target_end = vsize[gidx] - 1;
    if (!lane)
        selected_vrange[2 * gidx + 0] = target_start;
    if (!lane)
        selected_vrange[2 * gidx + 1] = target_end;

    int start0 = vrange[2 * vidx + 0];
    int end0 = start0 + valid_size[vidx] - 1;

    int curr_idx = target_start;

    if(merge_idx >= 0){
        int start1 = vrange[2 * merge_idx + 0];
        int end1 = start1 + valid_size[merge_idx] - 1;
        int e1 = start1;
        for(int e0 = start0; e0 <= end0; e0++){
            int u = adjacency_item(codes[e0]);
            while(e1 <= end1){
                int v = adjacency_item(codes[e1]);
                if (v < u){
                    selected_codes[curr_idx++] = adjacency_key(gidx, (vertex_ranks[v] - 1));
                    e1++;
                } else break;
            }
            selected_codes[curr_idx++] = adjacency_key(gidx, (vertex_ranks[u] - 1));
        }
        while(e1 <= end1){
            int v = adjacency_item(codes[e1++]);
            selected_codes[curr_idx++] = adjacency_key(gidx, (vertex_ranks[v] - 1));
        }
    }else{
        for (int e = start0 + lane; e <= end0; e += W) {
            selected_codes[target_start + (e - start0)] = adjacency_key(
                gidx, (vertex_ranks[adjacency_item(codes[e])] - 1));
        }
    }

    target_start = gidx > 0 ? fsize[gidx - 1] : 0;
    target_end = fsize[gidx] - 1;
    if (!lane)
        selected_frange[2 * gidx + 0] = target_start;
    if (!lane)
        selected_frange[2 * gidx + 1] = target_end;

    start0 = frange[2 * vidx + 0];
    end0 = start0 + valid_fsize[vidx] - 1;

    curr_idx = target_start;
    if(merge_idx >= 0){

        int start1 = frange[2 * merge_idx + 0];
        int end1 = start1 + valid_fsize[merge_idx] - 1;
        int f1 = start1;
        for(int f0 = start0; f0 <= end0; f0++){
            int a = adjacency_item(fcodes[f0]);
            while(f1 <= end1){
                int b = adjacency_item(fcodes[f1]);
                if (b < a){
                    selected_fcodes[curr_idx++] = adjacency_key(gidx, (face_ranks[b] - 1));
                    f1++;
                } else break;
            }
            selected_fcodes[curr_idx++] = adjacency_key(gidx, (face_ranks[a] - 1));
        }
        while(f1 <= end1){
            int b = adjacency_item(fcodes[f1++]);
            selected_fcodes[curr_idx++] = adjacency_key(gidx, (face_ranks[b] - 1));
        }
    }else{
        for (int fidx = start0 + lane; fidx <= end0; fidx += W) {
            selected_fcodes[target_start + (fidx - start0)] = adjacency_key(
                gidx, (face_ranks[adjacency_item(fcodes[fidx])] - 1));
        }
    }
}

std::vector<torch::Tensor> cuda_simplify(torch::Tensor v, torch::Tensor f, int num_faces, int max_iters, double time_budget_seconds, bool multiwave_qem, int locked_vertices) {

    using Clock = std::chrono::steady_clock;
    const bool has_budget = time_budget_seconds >= 0.0;
    const auto start = has_budget ? Clock::now() : Clock::time_point{};
    const auto check_deadline = [&] {
        if (has_budget && std::chrono::duration<double>(Clock::now() - start).count() >= time_budget_seconds) {
            throw MeshSimplificationTimeout("Detail decoding deadline exceeded during mesh simplification");
        }
    };
    check_deadline();

    const c10::cuda::CUDAGuard device_guard(v.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(v.get_device()).stream();
    const int threads = 128;
    int n_vertices = v.size(0), n_faces = f.size(0);

    // VERTEX QUADRICS AND MAIN DATA STRUCTURES
    auto quadrics = torch::empty({n_vertices, 13}, torch::TensorOptions().dtype(torch::kFloat64).device(v.device()));
    auto codes = torch::empty({n_faces * 6}, torch::TensorOptions().dtype(torch::kInt64).device(f.device()));
    auto fcodes = torch::empty({n_faces * 3}, torch::TensorOptions().dtype(torch::kInt64).device(f.device()));

    auto face_geometry = torch::empty({n_faces, 4}, v.options());
    setup_faces<<<(n_faces + threads - 1) / threads, threads, 0, stream>>>(
        n_faces, f.data_ptr<int>(), v.data_ptr<float>(),
        codes.data_ptr<int64_t>(), fcodes.data_ptr<int64_t>(),
        reinterpret_cast<float4*>(face_geometry.data_ptr<float>()));

    fcodes = std::get<0>(torch::_unique(fcodes, true /*sorted*/, false /*inverse index*/));
    codes = std::get<0>(torch::_unique(codes, true /*sorted*/, false /*inverse index*/));
    int n_edges = codes.size(0);

    // FIND INDEXES FOR DATA STRUCTURES
    auto vrange = torch::empty(
        {n_vertices, 2}, torch::TensorOptions().dtype(torch::kInt32).device(v.device())
    );
    auto frange = torch::empty(
        {n_vertices, 2}, torch::TensorOptions().dtype(torch::kInt32).device(v.device())
    );

    setup_ranges<<<(n_vertices + threads - 1) / threads, threads, 0, stream>>>(
        n_vertices,
        n_edges,
        codes.data_ptr<int64_t>(),
        vrange.data_ptr<int>(),
        n_faces,
        fcodes.data_ptr<int64_t>(),
        frange.data_ptr<int>(),
        reinterpret_cast<const int3*>(f.data_ptr<int>()),
        reinterpret_cast<const float3*>(v.data_ptr<float>()),
        quadrics.data_ptr<double>()
    );

    torch::Tensor cached_offsets, cached_costs, cached_poses, cached_mask;
    int prev_faces = n_faces + 1;
    for(int iter_idx = 0; n_faces > num_faces && prev_faces > n_faces && iter_idx < max_iters; iter_idx++){
        check_deadline();
        auto poses = torch::empty({n_edges, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(v.device()));
        auto costs = torch::empty({n_edges}, torch::TensorOptions().dtype(torch::kFloat32).device(v.device()));

        // FIND OPTIMAL COST/WEIGHT FOR EACH EDGE
        calculate_costs<<<(n_edges + threads - 1) / threads, threads, 0, stream>>>(
            n_edges, codes.data_ptr<int64_t>(), n_vertices, v.data_ptr<float>(), quadrics.data_ptr<double>(),
            n_faces, frange.data_ptr<int>(), fcodes.data_ptr<int64_t>(), costs.data_ptr<float>(),
            poses.data_ptr<float>(), cached_offsets.defined() ? cached_offsets.data_ptr<int>() : nullptr,
            vrange.data_ptr<int>(), cached_costs.defined() ? cached_costs.data_ptr<float>() : nullptr,
            cached_poses.defined() ? cached_poses.data_ptr<float>() : nullptr);

        // BAN NOT SUITABLE EDGES
        auto edges_mask = torch::empty({n_edges}, torch::TensorOptions().dtype(torch::kBool).device(v.device()));
        select_edges<<<(n_edges + threads - 1) / threads, threads, 0, stream>>>(
            n_edges, codes.data_ptr<int64_t>(), costs.data_ptr<float>(), poses.data_ptr<float>(),
            edges_mask.data_ptr<bool>(), n_vertices, v.data_ptr<float>(), vrange.data_ptr<int>(),
            frange.data_ptr<int>(), fcodes.data_ptr<int64_t>(), n_faces, f.data_ptr<int>(),
            cached_offsets.defined() ? cached_offsets.data_ptr<int>() : nullptr,
            cached_mask.defined() ? cached_mask.data_ptr<bool>() : nullptr,
            reinterpret_cast<float4*>(face_geometry.data_ptr<float>()), locked_vertices);
        cached_costs = torch::Tensor();
        cached_poses = torch::Tensor();
        cached_mask = torch::Tensor();
        cached_offsets = torch::Tensor();

        auto selected_edges = torch::nonzero(edges_mask).view({-1});
        if (selected_edges.size(0) < 1) break;
        const int max_collapse = (n_faces - num_faces + 1) / 2;
        if (selected_edges.size(0) > max_collapse) {
            auto order = costs.index({selected_edges}).argsort();
            selected_edges = selected_edges.index({order.slice(0, 0, max_collapse)});
        }
        check_deadline();

        int n_selected = selected_edges.size(0);
        if(n_selected < 1) break;

        const auto choose_wave = [&]() {
            auto mark_options = v.options().dtype(torch::kInt64);
            torch::Tensor marks;
            if (n_selected > n_vertices / 6) {
                marks = torch::empty({n_vertices}, mark_options);
                auto votes = torch::full_like(marks, -1);
                auto keys = reinterpret_cast<unsigned long long*>(votes.data_ptr<int64_t>());
                vote_endpoints<<<(n_selected + threads - 1) / threads, threads, 0, stream>>>(
                    n_selected, selected_edges.data_ptr<int64_t>(), codes.data_ptr<int64_t>(),
                    costs.data_ptr<float>(), n_vertices, keys
                );
                gather_votes<<<(n_vertices + threads - 1) / threads, threads, 0, stream>>>(
                    n_vertices, vrange.data_ptr<int>(), codes.data_ptr<int64_t>(), keys, marks.data_ptr<int64_t>()
                );
            } else {
                marks = torch::full({n_vertices}, INT64_MAX, mark_options);
                const int edges_per_block = threads / area_lanes;
                select_areas<<<1 + (n_selected - 1) / edges_per_block, threads, 0, stream>>>(
                    n_selected, selected_edges.data_ptr<int64_t>(), n_edges, codes.data_ptr<int64_t>(),
                    costs.data_ptr<float>(), marks.data_ptr<int64_t>(), n_vertices, vrange.data_ptr<int>()
                );
            }

            // FIND LOCAL MINIMAL EDGES FOR PARALLEL COLLAPSE
            auto minimal_edges = torch::empty({n_selected}, torch::TensorOptions().dtype(torch::kBool).device(v.device()));
            find_min_edges<<<(n_selected + threads - 1) / threads, threads, 0, stream>>>(
                n_selected,
                selected_edges.data_ptr<int64_t>(),
                n_edges,
                codes.data_ptr<int64_t>(),
                marks.data_ptr<int64_t>(),
                minimal_edges.data_ptr<bool>(),
                n_vertices,
                vrange.data_ptr<int>()
            );
            return selected_edges.index({minimal_edges});
        };

        if (!multiwave_qem) {
            selected_edges = choose_wave();
        } else {
            // Reserve winners on this snapshot, then commit the union once.
            std::vector<torch::Tensor> accepted;
            torch::Tensor reserved;
            // The input prefix already caps total disjoint winners at max_collapse.
            for (int wave = 0; wave < 4; ++wave) {
                auto wins = choose_wave();
                if (!wins.numel()) break;
                accepted.push_back(wins);
                if (wins.numel() == n_selected || wave == 3) break;
                check_deadline();
                if (!reserved.defined()) reserved = torch::zeros({n_vertices}, v.options().dtype(torch::kInt32));
                const int n_wins = wins.numel();
                check_reserved_rings<true><<<(n_wins + threads - 1) / threads, threads, 0, stream>>>(
                    n_wins, wins.data_ptr<int64_t>(), codes.data_ptr<int64_t>(), vrange.data_ptr<int>(),
                    n_vertices, reserved.data_ptr<int>(), nullptr);
                auto available = torch::empty({n_selected}, edges_mask.options());
                check_reserved_rings<false><<<(n_selected + threads - 1) / threads, threads, 0, stream>>>(
                    n_selected, selected_edges.data_ptr<int64_t>(), codes.data_ptr<int64_t>(), vrange.data_ptr<int>(),
                    n_vertices, reserved.data_ptr<int>(), available.data_ptr<bool>());
                selected_edges = selected_edges.index({available});
                n_selected = selected_edges.numel();
                if (!n_selected) break;
            }
            if (accepted.empty()) break;
            selected_edges = accepted.size() == 1 ? accepted.front() : torch::cat(accepted);
        }
        n_selected = selected_edges.numel();
        if(n_selected < 1){
            break;
        }

        // MAIN EDGE COLLAPSE FUNCTION (INVALIDATE EDGES/VERTEX LINKS/UPDATE POSITIONS AND QUADRICS)
        auto valid_edges = torch::full({n_edges}, true, torch::TensorOptions().dtype(torch::kBool).device(v.device()));
        auto valid_faces = torch::full({n_faces}, true, torch::TensorOptions().dtype(torch::kBool).device(v.device()));
        auto vlink = torch::full({n_vertices}, -1, torch::TensorOptions().dtype(torch::kInt32).device(v.device()));
        auto blink = torch::full({n_vertices}, -1, torch::TensorOptions().dtype(torch::kInt32).device(v.device()));

        auto merged_vertices = torch::empty({n_selected}, vlink.options());
        // Only build the reuse map in sparse-collapse rounds. A row is reusable
        // when neither endpoint nor either incident one-ring changed.
        const bool track = n_selected * 12LL < n_vertices;
        auto dirty = track ? torch::zeros({n_vertices}, vlink.options()) : torch::Tensor();
        collapse_edges<<<(n_selected + threads - 1) / threads, threads, 0, stream>>>(
            n_selected, selected_edges.data_ptr<int64_t>(), n_edges, codes.data_ptr<int64_t>(),
            poses.data_ptr<float>(), valid_edges.data_ptr<bool>(), n_faces, fcodes.data_ptr<int64_t>(),
            valid_faces.data_ptr<bool>(), n_vertices, vrange.data_ptr<int>(), frange.data_ptr<int>(),
            vlink.data_ptr<int>(), blink.data_ptr<int>(), v.data_ptr<float>(), quadrics.data_ptr<double>(),
            merged_vertices.data_ptr<int>(), track ? dirty.data_ptr<int>() : nullptr);

        // A winning edge removes one distinct vertex. The scans preserve the
        // original row order and give a one-based rank for every survivor.
        const int n_selected_vertices = n_vertices - n_selected;
        auto vertex_ranks = (vlink < 0).cumsum(0, torch::kInt32);
        auto selected_vertices = torch::empty({n_selected_vertices}, vlink.options().dtype(torch::kInt64));
        emit_kept_vertices<<<(n_vertices + threads - 1) / threads, threads, 0, stream>>>(
            n_vertices, vlink.data_ptr<int>(), vertex_ranks.data_ptr<int>(), selected_vertices.data_ptr<int64_t>()
        );

        if (track) {
            cached_offsets = torch::empty({n_selected_vertices}, vlink.options());
            cached_costs = costs;
            cached_poses = poses;
            cached_mask = edges_mask;
        }
        auto face_ranks = valid_faces.cumsum(0, torch::kInt32);
        const int n_selected_faces = face_ranks[n_faces - 1].item<int>();
        auto next_faces = torch::empty({n_selected_faces, 3}, f.options());
        auto new_face_geometry = torch::empty({n_selected_faces, 4}, v.options());
        compact_faces<<<(n_faces + threads - 1) / threads, threads, 0, stream>>>(
            n_faces, f.data_ptr<int>(), valid_faces.data_ptr<bool>(), face_ranks.data_ptr<int>(),
            vlink.data_ptr<int>(), vertex_ranks.data_ptr<int>(), next_faces.data_ptr<int>(),
            reinterpret_cast<float3*>(v.data_ptr<float>()), blink.data_ptr<int>(),
            reinterpret_cast<float4*>(face_geometry.data_ptr<float>()),
            reinterpret_cast<float4*>(new_face_geometry.data_ptr<float>()));
        face_geometry = new_face_geometry;

        // RESET DATA STRUCTURES FOR ALIVED VERTICES
        auto valid_size = torch::empty({n_vertices}, torch::TensorOptions().dtype(torch::kInt32).device(v.device()));
        auto vsize = torch::full({n_selected_vertices}, 0, torch::TensorOptions().dtype(torch::kInt32).device(v.device()));
        auto valid_fsize = torch::empty({n_vertices}, torch::TensorOptions().dtype(torch::kInt32).device(f.device()));
        auto fsize = torch::full({n_selected_vertices}, 0, torch::TensorOptions().dtype(torch::kInt32).device(f.device()));

        calculate_sizes<<<(n_vertices + threads - 1) / threads, threads, 0, stream>>>(
            n_vertices, vertex_ranks.data_ptr<int>(), vrange.data_ptr<int>(), vlink.data_ptr<int>(),
            valid_edges.data_ptr<bool>(), codes.data_ptr<int64_t>(), valid_size.data_ptr<int>(),
            vsize.data_ptr<int>(), n_faces, frange.data_ptr<int>(), valid_faces.data_ptr<bool>(),
            fcodes.data_ptr<int64_t>(), valid_fsize.data_ptr<int>(), fsize.data_ptr<int>(),
            track ? dirty.data_ptr<int>() : nullptr, track ? cached_offsets.data_ptr<int>() : nullptr);
        fsize.cumsum_(0);


        // some neighbor vertices may duplicate because of parallel reduction (only if not block the full neighbourhood)
        int n_merged = merged_vertices.size(0);

        calculate_duplicates<<<(n_merged + threads - 1) / threads, threads, 0, stream>>>(
            n_merged,
            merged_vertices.data_ptr<int>(),
            n_vertices,
            vertex_ranks.data_ptr<int>(),
            vrange.data_ptr<int>(),
            blink.data_ptr<int>(),
            codes.data_ptr<int64_t>(),
            valid_size.data_ptr<int>(),
            vsize.data_ptr<int>()
        );
        vsize.cumsum_(0);

        auto selected_vrange = torch::empty({n_selected_vertices, 2}, torch::TensorOptions().dtype(torch::kInt32).device(v.device()));
        auto selected_codes = torch::empty({vsize.index({vsize.size(0)-1}).item<int>()}, torch::TensorOptions().dtype(torch::kInt64).device(v.device()));
        auto selected_frange = torch::empty({n_selected_vertices, 2}, torch::TensorOptions().dtype(torch::kInt32).device(f.device()));
        auto selected_fcodes = torch::empty({n_selected_faces * 3}, torch::TensorOptions().dtype(torch::kInt64).device(f.device()));

        constexpr int W = 4;
        merge_edges<W><<<(n_selected_vertices + threads / W - 1) / (threads / W), threads, 0, stream>>>(
            n_selected_vertices, selected_vertices.data_ptr<int64_t>(), n_vertices,
            vertex_ranks.data_ptr<int>(), vlink.data_ptr<int>(), blink.data_ptr<int>(),
            vrange.data_ptr<int>(), valid_size.data_ptr<int>(), vsize.data_ptr<int>(),
            selected_vrange.data_ptr<int>(), codes.data_ptr<int64_t>(), selected_codes.data_ptr<int64_t>(),
            n_selected_faces, face_ranks.data_ptr<int>(), n_faces, valid_fsize.data_ptr<int>(),
            fsize.data_ptr<int>(), frange.data_ptr<int>(), fcodes.data_ptr<int64_t>(),
            selected_frange.data_ptr<int>(), selected_fcodes.data_ptr<int64_t>());

        // prepare data for next iteration
        n_vertices = n_selected_vertices;
        v = v.index({selected_vertices});
        quadrics = quadrics.index({selected_vertices});

        prev_faces = n_faces;
        n_faces = n_selected_faces;
        f = next_faces;
        frange = selected_frange;
        fcodes = selected_fcodes;

        n_edges = selected_codes.size(0);
        vrange = selected_vrange;
        codes = selected_codes;

    }

    check_deadline();
    return {v, f};
}
