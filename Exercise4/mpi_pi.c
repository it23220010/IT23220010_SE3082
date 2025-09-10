

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include <mpi.h>

// Simple portable PRNG (xorshift64*)
static inline uint64_t xs64(uint64_t *s) {
    uint64_t x = *s;
    // never allow zero state
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

// Convert to uniform double in [0,1)
static inline double urand01(uint64_t *s) {
    // Take top 53 bits -> double in [0,1)
    return (xs64(s) >> 11) * (1.0 / 9007199254740992.0); // 2^53
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // total number of random points (default 10 million)
    long long N = (argc > 1) ? atoll(argv[1]) : 10000000LL;

    // Block partition with remainder distributed to lower ranks
    long long base = N / size;
    long long rem  = N % size;
    long long my_trials = base + (rank < rem ? 1 : 0);

    // Seed PRNG uniquely per rank (time + rank mixed)
    uint64_t seed = (uint64_t)time(NULL);
    seed ^= 0x9e3779b97f4a7c15ULL * (uint64_t)(rank + 1);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    // Monte Carlo loop: count points inside unit circle
    unsigned long long local_hits = 0ULL;
    for (long long i = 0; i < my_trials; ++i) {
        double x = urand01(&seed);
        double y = urand01(&seed);
        if (x*x + y*y <= 1.0) local_hits++;
    }

    unsigned long long global_hits = 0ULL;
    MPI_Reduce(&local_hits, &global_hits, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    if (rank == 0) {
        double pi_est = 4.0 * ((double)global_hits / (double)N);

        // Optional: rough standard error estimate
        double p = pi_est / 4.0; // hit probability
        double stderr_pi = 4.0 * sqrt(p * (1.0 - p) / (double)N);

        printf("Samples (N):      %lld\n", N);
        printf("Processes:        %d\n", size);
        printf("Hits in circle:   %llu\n", (unsigned long long)global_hits);
        printf("Pi estimate:      %.10f\n", pi_est);
        printf("Std. error ~      %.6g\n", stderr_pi);
        printf("Time:             %.6f s\n", t1 - t0);
    }

    MPI_Finalize();
    return 0;
}
