#pragma once
#include <cstddef>

// Compact, disjoint index spaces for the CUDA update. This header also permits
// exhaustive host-side coverage tests of the exact device index mapping.
#ifdef __CUDACC__
#define WAVE_REGION_HD __host__ __device__
#else
#define WAVE_REGION_HD
#endif
struct UpdateRegion {
    int nx, ny, nz;
    std::size_t interior, boundary, x_faces, y_faces;
};
inline UpdateRegion make_update_region(int nx, int ny, int nz) {
    UpdateRegion r = {nx, ny, nz, 0, 0, 0, 0};
    const std::size_t volume = static_cast<std::size_t>(nx)*ny*nz;
    if (nx > 2 && ny > 2 && nz > 2) {
        r.interior = static_cast<std::size_t>(nx-2)*(ny-2)*(nz-2);
        r.x_faces = 2*static_cast<std::size_t>(ny)*nz;
        r.y_faces = 2*static_cast<std::size_t>(nx-2)*nz;
    }
    r.boundary = volume-r.interior;
    return r;
}

template<bool Interior>
WAVE_REGION_HD inline void update_coordinates(std::size_t t, const UpdateRegion& r,
                                              int& i, int& j, int& k) {
    if (Interior) {
        k=t%(r.nz-2)+2; t/=r.nz-2;
        j=t%(r.ny-2)+2; i=t/(r.ny-2)+2;
    } else if (r.interior == 0) {
        // Thin blocks have no interior; every owned point is boundary.
        k=t%r.nz+1; t/=r.nz; j=t%r.ny+1; i=t/r.ny+1;
    } else if (t < r.x_faces) {
        // Both x faces, including their edges and corners. z stays contiguous.
        const std::size_t plane=r.x_faces/2;
        i=t<plane?1:r.nx; t%=plane; j=t/r.nz+1; k=t%r.nz+1;
    } else if ((t-=r.x_faces) < r.y_faces) {
        // Both y faces, excluding the x faces already handled above.
        const std::size_t plane=r.y_faces/2;
        j=t<plane?1:r.ny; t%=plane; i=t/r.nz+2; k=t%r.nz+1;
    } else {
        // Both z faces, excluding all x/y face points.
        t-=r.y_faces;
        const std::size_t plane=static_cast<std::size_t>(r.nx-2)*(r.ny-2);
        k=t<plane?1:r.nz; t%=plane; i=t/(r.ny-2)+2; j=t%(r.ny-2)+2;
    }
}
#undef WAVE_REGION_HD
