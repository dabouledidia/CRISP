# CRISP: Correlation-Resilient Indexing via Subspace Partitioning

CRISP is a high-performance Approximate Nearest Neighbor (ANN) search framework designed specifically for very-high-dimensional vector spaces (up to D=4096). It belongs to the subspace collision family: the space is split into `M` disjoint subspaces, each indexed with an Inverted Multi-Index, and a point is scored by the number of subspaces in which it collides with the query. Unlike traditional fixed-pipeline indices, CRISP transforms the data only where its correlation structure requires it, stores the index in a cache-coherent layout, and answers queries through a multi-stage pipeline offering two modes that trade a recall guarantee against throughput.

## Key Features

- **Adaptive Preprocessing.** Automatically detects inter-dimensional correlation via a lightweight Spectral Check. It triggers a randomized orthogonal rotation only when necessary, so that every subspace becomes a random projection of the whole vector and its collisions carry information about global proximity, while bypassing the overhead entirely on naturally isotropic data. Two rotation kernels are implemented: a dense QR rotation (`O(N·D²)`, the default) and a Randomized Walsh-Hadamard Transform (`O(N·D·log D)`, via `--use-rwht`).

- **Cache-Coherent Indexing.** Replaces traditional fragmented, pointer-based inverted lists with a linearized cache coherent inverted index structure in order to maximize memory bandwidth and hardware prefetching efficiency.

- **Dual-Mode Query Engine.**
  - *Guaranteed Mode* (`--mode 0`): Provides rigorous theoretical lower bounds on recall derived from Hoeffding's inequality.
  - *Optimized Mode* (`--mode 1`): Maximizes throughput using rank-based weighted scoring, Hamming re-ranking, and ADSampling with dynamic patience termination.

## Build

**Requirements:** GCC (C++17), [Armadillo](https://arma.sourceforge.net/), [mlpack](https://www.mlpack.org/), OpenMP, and AVX-512.


```bash
make            # -> ./crisp  
```

## Usage

```bash
./crisp \
  --dataset-path      <base.fvecs>        \
  --query-path        <query.fvecs>       \
  --groundtruth-path  <groundtruth.ivecs> \
  --index-path        <index_file>        \
  --dataset-size      N                   \
  --query-size        Q                   \
  --k-size            K                   \
  --data-dimensionality      D            \
  --subspace-num             M            \
  --subspace-dimensionality  s            \
  --kmeans-num-centroid      C            \
  --kmeans-num-iters         I            \
  --collision-ratio          alpha        \
  --min-score-factor         theta        \
  --mode              <0|1>
```

### Options

Everything CRISP needs for a normal run:

| Option | Meaning |
|---|---|
| `--dataset-path` | Base vectors, `fvecs`. |
| `--query-path` | Query vectors, `fvecs`. |
| `--groundtruth-path` | Exact k-NN ground truth, `ivecs`. |
| `--index-path` | Where the index is written, or read from with `--load-index`. |
| `--dataset-size` | Number of base vectors, `N`. |
| `--query-size` | Number of queries, `Q`. |
| `--k-size` | Neighbours returned per query, `k`. |
| `--data-dimensionality` | `D`. |
| `--subspace-num` | Number of subspaces, `M`. |
| `--subspace-dimensionality` | Dimensionality of each subspace, `s`. |
| `--kmeans-num-centroid` | Centroids per half-subspace, `C`. Each subspace holds `C²` cells. |
| `--kmeans-num-iters` | k-means iterations during construction. |
| `--collision-ratio` | `alpha`. Fraction of the dataset each subspace's traversal visits before stopping. |
| `--min-score-factor` | `theta`. A point enters the candidate set when it collides in at least `theta · M` subspaces. |
| `--mode` | `0` = Guaranteed (exact verification, recall bound holds); `1` = Optimized (weighted scoring, Hamming re-ranking, ADSampling, patience). |
| `--load-index` | Skip construction and read the index from `--index-path`. |

The patience factor defaults to `15 · k` and can be overridden with the `PATIENCE_FACTOR` environment variable.

### Optional flags
 
 Not needed for a normal run.

| Option | Meaning |
|---|---|
| `--use-rwht` | Use the Randomized Walsh-Hadamard Transform instead of the dense QR rotation. Faster to build, but hits recall ceilings. |
| `--use-hamming` | `0`/`1` toggle Hamming re-ranking independently of the mode. |
| `--use-adsampling` | `0`/`1` toggle ADSampling independently of the mode. |

### Example

Fashion-MNIST, `D = 784`, split into 49 subspaces of 16 dimensions, Guaranteed Mode:

```bash
./crisp \
  --dataset-path datasets/fmnist/base.fvecs \
  --query-path   datasets/fmnist/query.fvecs \
  --groundtruth-path datasets/fmnist/groundtruth.ivecs \
  --index-path ./fmnist_index \
  --dataset-size 60000 --query-size 10000 --k-size 100 \
  --data-dimensionality 784 \
  --subspace-num 49 --subspace-dimensionality 16 \
  --kmeans-num-centroid 50 --kmeans-num-iters 2 \
  --collision-ratio 0.01 --min-score-factor 0.35 \
  --mode 0
```

The same index in Optimized Mode, without paying to rebuild it:

```bash
./crisp \
  --dataset-path datasets/fmnist/base.fvecs \
  --query-path   datasets/fmnist/query.fvecs \
  --groundtruth-path datasets/fmnist/groundtruth.ivecs \
  --index-path ./fmnist_index --load-index \
  --dataset-size 60000 --query-size 10000 --k-size 100 \
  --data-dimensionality 784 \
  --subspace-num 49 --subspace-dimensionality 16 \
  --kmeans-num-centroid 50 --kmeans-num-iters 2 \
  --collision-ratio 0.01 --min-score-factor 0.35 \
  --mode 1
```
Each run reports construction time, the rotation breakdown, peak and search-phase RSS, the index footprint, average query time, and Recall@k.

Input files follow the standard **fvecs** / **ivecs** binary format. Distances are Euclidean (L2); on unit-normalized vectors this induces the same ranking as cosine similarity.


## Datasets

The nine datasets that was used in the paper are available here:

**<https://drive.google.com/drive/folders/1IrksYXgpbf0tar4j0n66zm2o0zE-OG96?usp=sharing>**

| Dataset | Type | Cardinality | `D` | Queries | `k` |
|---|---|---|---|---|---|
| Gist | Image | 1,000,000 | 960 | 1,000 | 100 |
| Dbpedia-OpenAI | Text | 500,000 | 1,536 | 1,000 | 100 |
| Simplewiki-OpenAI | Text | 260,372 | 3,072 | 1,000 | 100 |
| Trevi | Image | 90,120 | 4,096 | 1,000 | 100 |
| Ccnews-nomic | Text | 495,328 | 768 | 1,000 | 100 |
| Agnews-mxbAI | Text | 769,382 | 1,024 | 1,000 | 100 |
| Imagenet | Text-to-Image | 1,281,167 | 640 | 1,000 | 100 |
| Fashion-MNIST | Image | 60,000 | 784 | 10,000 | 100 |
| MNIST | Image | 69,000 | 784 | 200 | 100 |

## Reference

If you use CRISP in your work, please cite:

```bibtex
@misc{dimitropoulos2026crispcorrelationresilientindexingsubspace,
      title={CRISP: Correlation-Resilient Indexing via Subspace Partitioning},
      author={Dimitris Dimitropoulos and Achilleas Michalopoulos and Dimitrios Tsitsigkos and Nikos Mamoulis},
      year={2026},
      eprint={2603.05180},
      archivePrefix={arXiv},
      primaryClass={cs.DB},
      url={https://arxiv.org/abs/2603.05180},
}
```

The paper is available at [arxiv.org/abs/2603.05180](https://arxiv.org/abs/2603.05180).
