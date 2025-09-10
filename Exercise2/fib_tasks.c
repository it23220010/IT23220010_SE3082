#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

// Parallel Fibonacci using OpenMP tasks
long long fib_task(int n, int cutoff) {
    if (n < 2) return n;

    long long x = 0, y = 0;

    if (n > cutoff) {
        #pragma omp task shared(x) firstprivate(n, cutoff)
        x = fib_task(n - 1, cutoff);

        #pragma omp task shared(y) firstprivate(n, cutoff)
        y = fib_task(n - 2, cutoff);

        #pragma omp taskwait
    } else {
        x = fib_task(n - 1, cutoff);
        y = fib_task(n - 2, cutoff);
    }

    return x + y;
}

long long fib_parallel(int n, int cutoff) {
    long long result = 0;
    #pragma omp parallel
    {
        #pragma omp single
        result = fib_task(n, cutoff);
    }
    return result;
}

int main(int argc, char **argv) {
    int n = (argc > 1) ? atoi(argv[1]) : 40;   // Fibonacci number to compute
    int cutoff = (argc > 2) ? atoi(argv[2]) : 20; // Task cutoff
    double t0 = omp_get_wtime();
    long long ans = fib_parallel(n, cutoff);
    double t1 = omp_get_wtime();

    printf("fib(%d) = %lld\n", n, ans);
    printf("Time: %.6f s (threads=%d, cutoff=%d)\n",
           t1 - t0, omp_get_max_threads(), cutoff);
    return 0;
}
