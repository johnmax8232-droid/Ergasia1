Building and running main_P - Phase 1

gcc -O2 -Wall -I starter -I src seq/main_p.c seq/p_matrix.c starter/data.c -lmatio -lm -o seq/main_p
./seq/main_p data/k49_norm_10NN

change the last line to com-Amazon or coPapersDBLP to run the code on different datasets

What it does?
It computes P from W by finding β with bisection and it compares it with reference file in the data folder
and prints the first element of β (and the reference one) and also prints max |beta - ref| 


----------------------------------------------------------------------------------------------------------------
Building and running main_attr - Phase 2

gcc -O2 -Wall -I starter -I src seq/main_attr.c seq/attraction.c seq/p_matrix.c starter/data.c -lmatio -lm -o seq/main_attr
./seq/main_attr data/k49_norm_10NN

as before change the last line to com-Amazon or coPapersDBLP to run the code on different datasets

What it does?
It again computes P and the attraction force and it compares it with the reference file
and prints the first element of Fattr (and the reference one) and also prints the relative error
max |Fattr - ref| / max|ref|



----------------------------------------------------------------------------------------------------------------
Building and running main_rep - Phase 3

gcc -O2 -Wall -I starter -I src seq/main_rep.c seq/bh.c starter/data.c -lmatio -lm -o seq/main_rep
./seq/main_rep data/k49_norm_10NN L direct

as before change the last line to com-Amazon or coPapersDBLP to run the code on different datasets
also change L (4,5,6,7,8,9,10) to change the depth of the fixed depth quad tree and put direct if you 
want to compute the repulsion directly O(n^2)

What it does?
It builds the fixed depth (L) quad tree, it calculates the masses for each square and computes the repulsion force
(Barnes-Hut walk).
Also it computes repulsion directly O(n^2) if said so.
And it finally compares with the refence file by printing:
The relaive error of Z
The first element of Frep and ref
The relative error of Frep: max|Frep - ref| / max|ref|
And the time of direct and relative errors for Z and Frep
----------------------------------------------------------------------------------------------------------------
Building and running main_seq - RUNNING THE WHOLE PIPELINE

gcc -O2 -Wall -I starter -I src seq/main_seq.c seq/p_matrix.c seq/attraction.c seq/bh.c starter/data.c -lmatio -lm -o seq/main_seq
./seq/main_seq data/k49_norm_10NN 7

you can change the dataset and the L depth

What it does?
It runs the whole pipeline computing P, attraction, building the quadtree, centers of mass and the walk (repulsion).
It then assembles the gradient (our final goal). Anf finally prints the time of each phase and the errors against 
the reference, and saves everything.
----------------------------------------------------------------------------------------------------------------
Building and running main_seq for the sequential and for the openmp versions and cmpbin

# 1. Compile once (independent of dataset)
# sequential (from seq/)
gcc -O2 -I starter -I seq seq/main_seq.c seq/p_matrix.c seq/attraction.c seq/bh.c starter/data.c -lmatio -lm -o seq/main_seq
# OpenMP (from omp/)
gcc -O2 -fopenmp -I starter -I omp omp/main_seq.c omp/p_matrix.c omp/attraction.c omp/bh.c starter/data.c -lmatio -lm -o omp/main_omp
gcc -O2 omp/cmpbin.c -lm -o omp/cmpbin

# 2. Set dataset/params and run
G=k49_norm_10NN L=7 T=4

./seq/main_seq "data/$G" "$L" && \
mv "results/${G}-seq.bin" "results/${G}-sequential.bin" && \
OMP_NUM_THREADS="$T" ./omp/main_omp "data/$G" "$L" && \
mv "results/${G}-seq.bin" "results/${G}-omp${T}.bin" && \
./omp/cmpbin "results/${G}-sequential.bin" "results/${G}-omp${T}.bin"

you can change:
G = graph name (k49_norm_10NN, com-Amazon, coPaperDBLP)
L = depth of quadtree
T = num of threads (1,2,4,8,12) 

What it does?
It runs both the sequential version and the openMP version and prints their results.
It then compares the results of the two version by printing AGREE or DIIFER based on
Z: rel diff 
beta: rel diff
Fattr: rel diff 
Frep: rel diff 
grad: rel diff 
All of them should be below 1e-9
----------------------------------------------------------------------------------------------------------------
Visualiser

# 1. Compile once (independent of dataset)
gcc -O2 -Wno-unknown-pragmas -I starter -I seq seq/embed.c seq/p_matrix.c seq/attraction.c seq/bh.c starter/data.c -lmatio -lm -o seq/embed
gcc -O2 -fopenmp -I starter -I omp omp/embed.c omp/p_matrix.c omp/attraction.c omp/bh.c starter/data.c -lmatio -lm -o omp/embed

# 2. Set graph and parameters, then run
G=k49_norm_10NN ITERS=300 U1=10 U2=30 TH=0.5

./seq/embed "data/$G" --tag seq --iters "$ITERS" --u "$U1" --theta "$TH" && \
./omp/embed "data/$G" --tag omp --iters "$ITERS" --u "$U1" --theta "$TH" && \
./omp/embed "data/$G" --tag omp --iters "$ITERS" --u "$U2" --theta "$TH" && \
python3 plot_embedding.py "${G}.png" \
  "results/${G}-seq-u${U1}-th${TH}.bin" \
  "results/${G}-omp-u${U1}-th${TH}.bin" \
  "results/${G}-omp-u${U2}-th${TH}.bin"

For com-Amazon change G and add --gray0 at the very end
----------------------------------------------------------------------------------------------------------------
Build and run main_seq for pthreads and cmpbin

gcc -O2 -pthread -I starter -I pthreads pthreads/main_seq.c pthreads/pt.c pthreads/p_matrix.c pthreads/attraction.c pthreads/bh.c starter/data.c -lmatio -lm -o pthreads/main_pt
gcc -O2 pthreads/cmpbin.c -lm -o pthreads/cmpbin
PT_NUM_THREADS=4 ./pthreads/main_pt data/k49_norm_10NN 7
mv results/k49_norm_10NN-seq.bin results/k49_norm_10NN-pt4.bin
./pthreads/cmpbin results/k49_norm_10NN-sequential.bin results/k49_norm_10NN-pt4.bin

change PT_NUM_THREADS (1,2,4,8,12)

To run for a different dataset use (running firstly the sequential version for the dataset)

./seq/main_seq data/com-Amazon 8
mv results/com-Amazon-seq.bin results/com-Amazon-sequential.bin
PT_NUM_THREADS=12 ./pthreads/main_pt data/com-Amazon 8
mv results/com-Amazon-seq.bin results/com-Amazon-pt12.bin
./pthreads/cmpbin results/com-Amazon-sequential.bin results/com-Amazon-pt12.bin

./seq/main_seq data/coPapersDBLP 8
mv results/coPapersDBLP-seq.bin results/coPapersDBLP-sequential.bin
PT_NUM_THREADS=12 ./pthreads/main_pt data/coPapersDBLP 8
mv results/coPapersDBLP-seq.bin results/coPapersDBLP-pt12.bin
./pthreads/cmpbin results/coPapersDBLP-sequential.bin results/coPapersDBLP-pt12.bin

What it does?
The same as the previous one but for the pthreads implementation
----------------------------------------------------------------------------------------------------------------
CPU and mem characteristics

lscpu | grep -E "Model name|Thread|Core|Socket"
free -h

Model name, Threads per core, Cores per socket, Socket
----------------------------------------------------------------------------------------------------------------
Build and run main_seq for openCILK and cmpbin

clang -O2 -fopencilk -I starter -I cilk cilk/main_seq.c cilk/p_matrix.c cilk/attraction.c cilk/bh.c starter/data.c -lmatio -lm -o cilk/main_cilk
clang -O2 cilk/cmpbin.c -lm -o cilk/cmpbin

CILK_NWORKERS=4 ./cilk/main_cilk data/k49_norm_10NN 7
mv results/k49_norm_10NN-seq.bin results/k49_norm_10NN-cilk4.bin
./cilk/cmpbin results/k49_norm_10NN-sequential.bin results/k49_norm_10NN-cilk4.bin

change CILK_NWORKERS (1,2,4,8,12)

What it does?
The same as the previous one but for the openCILK implementation
----------------------------------------------------------------------------------------------------------------
Compilers versions

gcc --version
clang --version
----------------------------------------------------------------------------------------------------------------
Build the 4 version seq, omp, pthreads, cilk and the cmpbin 
Run the benchmark

# 1. Sequential
gcc -O2 -I starter -I seq seq/main_seq.c seq/p_matrix.c seq/attraction.c seq/bh.c starter/data.c -lmatio -lm -o seq/main_seq

# 2. OpenMP
gcc -O2 -fopenmp -I starter -I omp omp/main_seq.c omp/p_matrix.c omp/attraction.c omp/bh.c starter/data.c -lmatio -lm -o omp/main_omp

# 3. Pthreads
gcc -O2 -pthread -I starter -I pthreads pthreads/main_seq.c pthreads/pt.c pthreads/p_matrix.c pthreads/attraction.c pthreads/bh.c starter/data.c -lmatio -lm -o pthreads/main_pt

# 4. OpenCilk
clang -O2 -fopencilk -I starter -I cilk cilk/main_seq.c cilk/p_matrix.c cilk/attraction.c cilk/bh.c starter/data.c -lmatio -lm -o cilk/main_cilk

# 5. Binary comparator (required in omp/)
gcc -O2 omp/cmpbin.c -lm -o omp/cmpbin

GRAPHS="..." THREADS="..." bash scripts/bench.sh 5 2>&1 | tee results/bench.log
                                                 |
                                                 V
                                            repetitions

GRAPHS: k49_norm_10NN:7 com-Amazon:8 coPapersDBLP:8
THREADS: 1 2 4 8 12

Those are the defaults if we dont put the GRAPHS and THREADS variables at the start
----------------------------------------------------------------------------------------------------------------
Plot the benchmark

python3 scripts/plot_bench.py
----------------------------------------------------------------------------------------------------------------
L Sweep (finding the best L)

bash scripts/sweep_L.sh 3
                        |
                        V
                   repetitions
----------------------------------------------------------------------------------------------------------------
Direct against Barnes–Hut

seq
gcc -O2 -I starter -I seq scripts/crossover.c seq/bh.c starter/data.c -lmatio -lm -o seq/crossover
./seq/crossover data/k49_norm_10NN seq 5

omp
gcc -O2 -fopenmp -I starter -I omp scripts/crossover.c omp/bh.c starter/data.c -lmatio -lm -o omp/crossover
OMP_NUM_THREADS=12 ./omp/crossover data/k49_norm_10NN omp 5