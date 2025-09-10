#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long long N = (argc > 1) ? atoll(argv[1]) : 10000000LL;

    long long base = N / size;
    long long rem  = N % size;

    long long my_count = base + (rank < rem ? 1 : 0);
    long long start    = rank * base + (rank < rem ? rank : rem) + 1; // 1-based
    long long end      = start + my_count - 1;

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    unsigned long long local = 0ULL;
    for (long long x = start; x <= end; ++x) local += (unsigned long long)x;

    unsigned long long global = 0ULL;
    MPI_Reduce(&local, &global, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    if (rank == 0) {
        unsigned long long expected = (unsigned long long)N * (N + 1ULL) / 2ULL;
        printf("Sum 1..%lld = %llu\n", N, global);
        printf("Expected    = %llu%s\n", expected, (expected == global ? "  (OK)" : "  (MISMATCH!)"));
        printf("Procs=%d  Time=%.6f s\n", size, t1 - t0);
    }

    MPI_Finalize();
    return 0;
}