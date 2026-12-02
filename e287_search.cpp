#include <iostream>
#include <unordered_set>
#include <vector>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <omp.h>

using namespace std;
using namespace std::chrono;

#ifndef START_MIN
#define START_MIN 12
#endif
#ifndef START_MAX
#define START_MAX 25
#endif
#ifndef FORCE_NEXT
#define FORCE_NEXT 0
#endif

const long double EPSILON = 1e-15L;
const int TIME_CAP_SEC = 21600; // 6 hours max

struct ThreadContext {
    unordered_set<uint64_t> dead;
    long long nodes = 0;
    vector<int> found_path;
};

inline uint64_t get_hash(int d, long double rem) {
    return (uint64_t)d * 1000000007ULL ^ (uint64_t)(rem * 1000000000000000.0L);
}

int dfs(int d, long double rem, vector<int>& path, ThreadContext& ctx, steady_clock::time_point t0) {
    ctx.nodes++;
    
    if (abs(rem) < EPSILON) {
        ctx.found_path = path;
        return 1; 
    }

    auto now = steady_clock::now();
    if (duration_cast<seconds>(now - t0).count() > TIME_CAP_SEC) return 2; 
    if (rem < (1.0L / (d + 2)) - EPSILON) return 0;
    
    uint64_t h = get_hash(d, rem);
    if (ctx.dead.count(h)) return 0;

    if (rem < (1.0L / (d + 1)) - EPSILON) {
        path.push_back(d + 2);
        int res = dfs(d + 2, rem - 1.0L / (d + 2), path, ctx, t0);
        if (res != 0) return res;
        path.pop_back();
    } else {
        for (int v : {d + 1, d + 2}) {
            long double new_rem = rem - (1.0L / v);
            if (new_rem >= -EPSILON) {
                path.push_back(v);
                int res = dfs(v, new_rem, path, ctx, t0);
                if (res != 0) return res;
                path.pop_back();
            }
        }
    }

    ctx.dead.insert(h);
    // 错题本超过 4000 万条就清空，防止内存撑爆 GitHub 的机器
    if (ctx.dead.size() > 40000000) {
        ctx.dead.clear();
    }
    
    return 0;
}

int main() {
    cout << "=== Cloud Engine Started ===" << endl;
    cout << "Searching n1 from " << START_MIN << " to " << START_MAX << endl;

    #pragma omp parallel for schedule(dynamic)
    for (int a = START_MIN; a <= START_MAX; a++) {
        
        ThreadContext ctx;
        vector<int> path = {a};
        int status = 0;
        auto thread_t0 = steady_clock::now();
        
        if (FORCE_NEXT > 0) {
            // 强制起点逻辑：直接从 a 跳到 FORCE_NEXT
            long double rem = 1.0L - (1.0L / a) - (1.0L / FORCE_NEXT);
            path.push_back(FORCE_NEXT);
            status = dfs(FORCE_NEXT, rem, path, ctx, thread_t0);
        } else {
            // 默认正常起点逻辑
            status = dfs(a, 1.0L - (1.0L / a), path, ctx, thread_t0);
        }
        
        auto ms = duration_cast<milliseconds>(steady_clock::now() - thread_t0).count();

        #pragma omp critical
        {
            if (status == 1) {
                cout << "\n*** COUNTEREXAMPLE FOUND !!! ***" << endl;
                cout << "n1=" << a << ": ";
                for (int v : ctx.found_path) cout << v << " ";
                cout << "\n" << endl;
            } else if (status == 2) {
                cout << "n1=" << a << " FORCE_NEXT=" << FORCE_NEXT << ": TIMEOUT (" << ctx.nodes << " nodes, " << ms / 1000.0 << "s)" << endl;
            } else {
                cout << "n1=" << a << " FORCE_NEXT=" << FORCE_NEXT << ": exhausted (" << ctx.nodes << " nodes, " << ms / 1000.0 << "s)" << endl;
            }
        }
    }
    cout << "All tasks completed!" << endl;
    return 0;
}
