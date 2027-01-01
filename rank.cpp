#include <algorithm>
#include <numeric>
#include <vector>

extern "C" void measure(int queries, const int* offsets, const float* scores,
                        const double* ties, const unsigned char* relevant,
                        const int* ids, int* ranks, int* top) {
    auto precedes = [&](int i, int j) {
        if (scores[i] == scores[j]) return ties[i] < ties[j];
        return scores[i] > scores[j];
    };

    for (int q = 0; q < queries; ++q) {
        const int first = offsets[q], end = offsets[q + 1];
        const int limit = std::min(10, end - first);
        std::vector<int> order(end - first);
        std::iota(order.begin(), order.end(), first);
        std::partial_sort(order.begin(), order.begin() + limit, order.end(), precedes);
        for (int j = 0; j < limit; ++j) top[10 * q + j] = ids[order[j]];

        // Positive ranks are needed beyond the displayed list for reciprocal rank.
        for (int j = first; j < end; ++j) {
            if (!relevant[j]) continue;
            int position = 1;
            for (int i = first; i < end; ++i) position += precedes(i, j);
            ranks[j] = position;
        }
    }
}
