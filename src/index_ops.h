#pragma once
#include <iostream>
#include <vector>
#include <mlpack/methods/kmeans/kmeans.hpp>
#include <armadillo>
#include <unordered_map>
#include <omp.h>
#include <sys/time.h>

#include "utils.h"

using namespace std;

/* 

data[subspace_idx]: Contiguous array of point IDs

offsets[subspace_idx][bucket_idx]: Start index in 'data' for the bucket

To iterate bucket 'b' in subspace 's':
    start = offsets[s][b]
    end = offsets[s][b+1]
    points = data[s][start...end]

*/

struct InvertedIndex {
    vector<vector<int>> data;
    vector<vector<int>> offsets;

    size_t size_in_bytes() const {
        size_t total = 0;
        total += data.capacity() * sizeof(vector<int>);
        total += offsets.capacity() * sizeof(vector<int>);
        
        for (const auto& v : data) {
            total += v.capacity() * sizeof(int);
        }
        for (const auto& v : offsets) {
            total += v.capacity() * sizeof(int);
        }
        return total;
    }
};

#ifdef USE_HASHMAP_INDEX
using FLAT_INDEX_TYPE = vector<unordered_map<pair<int, int>, vector<int>, hash_pair>>;
#else
using FLAT_INDEX_TYPE = InvertedIndex;
#endif


inline size_t index_footprint_bytes(const FLAT_INDEX_TYPE &indexes) {
#ifdef USE_HASHMAP_INDEX

    const size_t node_overhead = sizeof(void *)              // _M_nxt
                               + sizeof(size_t)              // cached hash code
                               + sizeof(pair<int, int>)      // key
                               + sizeof(vector<int>);        // value header
    size_t total = indexes.capacity() * sizeof(unordered_map<pair<int, int>,
                                                             vector<int>, hash_pair>);
    for (const auto &table : indexes) {
        total += table.bucket_count() * sizeof(void *);
        total += table.size() * node_overhead;
        for (const auto &kv : table) {
            total += kv.second.capacity() * sizeof(int);
        }
    }
    return total;
#else
    return indexes.size_in_bytes();
#endif
}

void load_indexes(char * index_path, FLAT_INDEX_TYPE &indexes, float * centroids_list, long int dataset_size, int kmeans_dim, int subspace_num, int kmeans_num_centroid);

void generate_indexes(const std::vector<float> &dataset, FLAT_INDEX_TYPE &indexes, long int dataset_size, float * centroids_list, int kmeans_dim, int subspace_num, int subspace_dimensionality, int data_dimensionality, int kmeans_num_centroid, int kmeans_num_iters, long int &index_time);

void save_indexes(char * index_path, FLAT_INDEX_TYPE &indexes, float * centroids_list, long int dataset_size, int kmeans_dim, int subspace_num, int kmeans_num_centroid);