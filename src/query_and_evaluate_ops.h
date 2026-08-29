#pragma once
#include <iostream>
#include <vector>
#include <mlpack/methods/kmeans/kmeans.hpp>
#include <armadillo>
#include <unordered_map>
#include <omp.h>
#include <sys/time.h>
#include <queue>
#include "distance_ops.h"

using namespace std;

struct Compare {
    bool operator()(const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first;
    }
};

#include "utils.h"
#include "distance_ops.h"
#include "index_ops.h"

extern long int total_voting_time;

extern long int total_traversal_time;


void gen_adsampling_ratios(int dim);


void exec_query(float * dataset, uint64_t * binary_dataset, int ** &queryknn_results, long int dataset_size, int data_dimensionality, int query_size, int k_size, float * querypoints, FLAT_INDEX_TYPE &indexes, float * &centroids_list, int subspace_num, int subspace_dimensionality, int kmeans_num_centroid, int kmeans_dim, int collision_num, int number_of_threads, long int &query_time, float min_score_factor, int kappa, int patience, bool use_bq_pruning, int bq_blocks, int threshold, int min_checks, int use_hamming = -1, int use_adsampling = -1);

void multi_sequence_vote(FLAT_INDEX_TYPE &indexes, vector<uint8_t> &collision_count, vector<float> &first_half_dists, vector<int> &first_half_idx, vector<float> &second_half_dists, vector<int> &second_half_idx, int collision_num, int kmeans_num_centroid, int subspace_idx, int k_size, int kappa);

#include <math.h>
void evaluate_recall_and_ratio(float * dataset, float * querypoints, long int dataset_size, int data_dimensionality, int ** queryknn_results, long int ** gt, int query_size, int k_size);

float recall_at_k(int ** queryknn_results, long int ** gt, int query_size, int k, long int dataset_size);