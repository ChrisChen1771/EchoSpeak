#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

extern "C" void alignment(const float* x, int n, const float* ref, int m,
                          int frames, int dim, int radius, int symmetric, float* result) {
    const float inf = 1.0e20f;
    std::vector<float> prev(frames + 1), next(frames + 1);
    for (int i = 0; i < n; ++i) {
        for (int j = symmetric ? i : 0; j < m; ++j) {
            if (symmetric && i == j) { result[i*m+j] = 0; continue; }
            const float* a = x + i*frames*dim;
            const float* b = ref + j*frames*dim;
            std::fill(prev.begin(), prev.end(), inf);
            std::fill(next.begin(), next.end(), inf);
            prev[0] = 0.f;
            for (int t = 1; t <= frames; ++t) {
                int first = std::max(1, t-radius);
                int last = std::min(frames, t+radius);
                next[first-1] = inf;
                for (int s = first; s <= last; ++s) {
                    const float* aa = a + (t-1)*dim;
                    const float* bb = b + (s-1)*dim;
                    float d = 0.f;
                    for (int k = 0; k < dim; ++k) {
                        float diff = aa[k] - bb[k];
                        d += diff*diff;
                    }
                    d /= dim;
                    // Diagonal accounts for one frame in both clips. The other
                    // steps cover one frame and incur a mild warp penalty.
                    next[s] = std::min(prev[s-1]+d, std::min(prev[s],next[s-1])+.5f*d+.020f);
                }
                if (last < frames) next[last+1] = inf;
                prev.swap(next);
            }
            float val = prev[frames] / frames;
            result[i*m+j] = val;
            if (symmetric) result[j*m+i] = val;
        }
    }
}
