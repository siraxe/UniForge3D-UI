#ifndef LIBREPAIR_COMMON_CUDA_H
#define LIBREPAIR_COMMON_CUDA_H

#include <cuda_runtime.h>

#include <cmath>

__host__ __device__ inline int global_idx() {
    return int(blockIdx.x * blockDim.x + threadIdx.x);
}

__host__ __device__ inline double3 make_double3_scalar(double value) {
    return make_double3(value, value, value);
}

__host__ __device__ inline double3 operator+(const double3& a, const double3& b) {
    return make_double3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__host__ __device__ inline double3 operator-(const double3& a, const double3& b) {
    return make_double3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__host__ __device__ inline double3 operator-(const double3& a) {
    return make_double3(-a.x, -a.y, -a.z);
}

__host__ __device__ inline double3 operator*(const double3& a, double b) {
    return make_double3(a.x * b, a.y * b, a.z * b);
}

__host__ __device__ inline double3 operator*(double b, const double3& a) {
    return a * b;
}

__host__ __device__ inline double3 operator/(const double3& a, double b) {
    return make_double3(a.x / b, a.y / b, a.z / b);
}

__host__ __device__ inline double dot(const double3& a, const double3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__host__ __device__ inline double3 cross(const double3& a, const double3& b) {
    return make_double3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__host__ __device__ inline double length_sq(const double3& a) {
    return dot(a, a);
}

__host__ __device__ inline double length(const double3& a) {
    return sqrt(length_sq(a));
}

__host__ __device__ inline double3 normalize(const double3& a) {
    const double len = length(a);
    return len > 0.0 ? a / len : make_double3(0.0, 0.0, 0.0);
}

__host__ __device__ inline double3 abs3(const double3& a) {
    return make_double3(fabs(a.x), fabs(a.y), fabs(a.z));
}

__host__ __device__ inline double3 min3(const double3& a, const double3& b) {
    return make_double3(fmin(a.x, b.x), fmin(a.y, b.y), fmin(a.z, b.z));
}

__host__ __device__ inline double3 max3(const double3& a, const double3& b) {
    return make_double3(fmax(a.x, b.x), fmax(a.y, b.y), fmax(a.z, b.z));
}

__host__ __device__ inline double clampd(double value, double lo, double hi) {
    return fmin(fmax(value, lo), hi);
}

#endif
