
#include <vector>
#include <cmath>
#include <iostream>
#include "query_and_evaluate_ops.h"
#include <algorithm> 
#include <queue> 
#include <immintrin.h> 
#include "quantization.h"
using namespace std;
#include <chrono>

std::vector<float> adsampling_ratios;
size_t adsampling_step = 32; // Default

long int total_voting_time = 0;        // Phase 1, only under -DPHASE_TIMERS


long int total_traversal_time = 0;






void gen_adsampling_ratios(int dim) {

    float epsilon0 = 2.1; // Default from PDX implementation.

    adsampling_step = 32;
    int num_checks = dim / adsampling_step; 
    adsampling_ratios.resize(num_checks);

    for (int i = 0; i < num_checks; ++i) {
        int d = (i + 1) * adsampling_step;
        float ratio_val = (1.0f * d / dim) * std::pow(1.0f + epsilon0 / std::sqrt(d), 2);
        if (ratio_val > 1.0f) ratio_val = 1.0f; // Clip at 1.0
        adsampling_ratios[i] = ratio_val;
    }
}


void exec_query(float * dataset, uint64_t * binary_dataset, int ** &queryknn_results, long int dataset_size, int data_dimensionality, int query_size, int k_size, float * querypoints, FLAT_INDEX_TYPE &indexes, float * &centroids_list, int subspace_num, int subspace_dimensionality, int kmeans_num_centroid, int kmeans_dim, int collision_num, int number_of_threads, long int &query_time, float min_score_factor, int kappa, int patience, bool use_bq_pruning, int bq_blocks, int threshold, int min_checks, int use_hamming, int use_adsampling) {

    const bool ham = (use_hamming < 0) ? (kappa != 0) : (use_hamming != 0);
    const bool ads = (use_adsampling < 0) ? (kappa != 0) : (use_adsampling != 0);

    struct timeval start_query, end_query;
    gettimeofday(&start_query, NULL);
    
    vector<vector<uint8_t>> thread_buffers(number_of_threads, vector<uint8_t>(dataset_size, 0));
    struct alignas(64) ThreadData {
        vector<int> candidate_idx;
        char padding[64 - sizeof(vector<int>)];
    };
    vector<ThreadData> thread_candidate_idxs(number_of_threads);
    for(auto& t : thread_candidate_idxs) t.candidate_idx.reserve(collision_num * 3);

    vector<vector<float>> thread_first_half_dists(number_of_threads, vector<float>(kmeans_num_centroid));
    vector<vector<float>> thread_second_half_dists(number_of_threads, vector<float>(kmeans_num_centroid));
    vector<vector<int>> thread_first_half_idx(number_of_threads, vector<int>(kmeans_num_centroid));
    vector<vector<int>> thread_second_half_idx(number_of_threads, vector<int>(kmeans_num_centroid));


    long long voting_ns = 0;
    long long traversal_ns = 0;
    (void)voting_ns; (void)traversal_ns;

#ifdef PHASE_TIMERS
    #pragma omp parallel for num_threads(number_of_threads) schedule(dynamic) \
            reduction(+:voting_ns, traversal_ns)
#else
    #pragma omp parallel for num_threads(number_of_threads) schedule(dynamic)
#endif
    for (int i = 0; i < query_size; i++) {
#ifdef PHASE_TIMERS
        std::chrono::high_resolution_clock::time_point phase_start, phase_end;
#endif

        int thread_id = omp_get_thread_num();
        vector<uint8_t>& collision_count = thread_buffers[thread_id];
        
        std::fill(collision_count.begin(), collision_count.end(), 0);
        
        // PHASE 1: CANDIDATE VOTING
#ifdef PHASE_TIMERS
        phase_start = std::chrono::high_resolution_clock::now();
#endif
        
        vector<float>& first_half_dists = thread_first_half_dists[thread_id];
        vector<float>& second_half_dists = thread_second_half_dists[thread_id];
        vector<int>& first_half_idx = thread_first_half_idx[thread_id];
        vector<int>& second_half_idx = thread_second_half_idx[thread_id];

        for (int j = 0; j < subspace_num; j++) {
            faiss::fvec_L2sqr_batch_avx512(
                querypoints + i * data_dimensionality + j * subspace_dimensionality,
                &centroids_list[j * 2 * kmeans_num_centroid * kmeans_dim],
                kmeans_num_centroid,
                kmeans_dim,
                first_half_dists.data());

            iota(first_half_idx.begin(), first_half_idx.end(), 0);
            sort(first_half_idx.begin(), first_half_idx.end(), [&first_half_dists](int i1, int i2) {return first_half_dists[i1] < first_half_dists[i2];});

            faiss::fvec_L2sqr_batch_avx512(
                querypoints + i * data_dimensionality + j * subspace_dimensionality + kmeans_dim,
                &centroids_list[(j * 2 + 1) * kmeans_num_centroid * kmeans_dim],
                kmeans_num_centroid,
                kmeans_dim,
                second_half_dists.data());

            iota(second_half_idx.begin(), second_half_idx.end(), 0);
            sort(second_half_idx.begin(), second_half_idx.end(), [&second_half_dists](int i1, int i2) {return second_half_dists[i1] < second_half_dists[i2];});

#ifdef PHASE_TIMERS
            auto trav_start = std::chrono::high_resolution_clock::now();
#endif
            multi_sequence_vote(indexes, collision_count, first_half_dists, first_half_idx, second_half_dists, second_half_idx, collision_num, kmeans_num_centroid, j, k_size, kappa);
#ifdef PHASE_TIMERS
            traversal_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::high_resolution_clock::now() - trav_start).count();
#endif
        }

        vector<int>& candidate_idx = thread_candidate_idxs[thread_id].candidate_idx;
        candidate_idx.clear();
        
        // AVX-512 Optimized Candidate Selection
        // Processes 64 elements per iteration
        __m512i v_threshold = _mm512_set1_epi8((uint8_t)threshold);
        int j = 0;
        
        // Main loop - process 64 elements at a time
        for (; j <= dataset_size - 64; j += 64) {
            __m512i v_counts = _mm512_loadu_si512((const __m512i*)&collision_count[j]);
            
            // Compare unsigned bytes: returns mask of 1s where count >= threshold
            __mmask64 mask = _mm512_cmpge_epu8_mask(v_counts, v_threshold);
            
            // Fast skip if no candidates in this block
            if (mask == 0) continue;
            
            // Extract indices from mask
            while (mask) {
                int bit_pos = __builtin_ctzll(mask);
                candidate_idx.push_back(j + bit_pos);
                mask &= mask - 1; // clear lowest set bit
            }
        }
        
        // Handle remaining elements scalar way
        for (; j < dataset_size; j++) {
            if (collision_count[j] >= threshold) {
                candidate_idx.push_back(j);
            }
        }
        
#ifdef PHASE_TIMERS
#ifdef PHASE_TIMERS
        phase_end = std::chrono::high_resolution_clock::now();
#endif
        voting_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            phase_end - phase_start).count();
#endif


        // PHASE 2: CANDIDATE RANKING/SORTING (fallback mechanism if not enough candidates)
#ifdef PHASE_TIMERS
        phase_start = std::chrono::high_resolution_clock::now();
#endif
        
        if (candidate_idx.size() < k_size) {
             priority_queue<pair<int, int>, vector<pair<int, int>>, greater<pair<int, int>>> top_candidates;
             for (int j = 0; j < dataset_size; j++) {
                 if (collision_count[j] > 0) {
                     if (top_candidates.size() < k_size) {
                         top_candidates.push({collision_count[j], j});
                     } else if (collision_count[j] > top_candidates.top().first) {
                         top_candidates.pop();
                         top_candidates.push({collision_count[j], j});
                     }
                 }
             }
             candidate_idx.clear();
             while(!top_candidates.empty()) {
                 candidate_idx.push_back(top_candidates.top().second);
                 top_candidates.pop();
             }
             while (candidate_idx.size() < k_size) {
                 candidate_idx.push_back(0); 
             }
         }
         
#ifdef PHASE_TIMERS
         phase_end = std::chrono::high_resolution_clock::now();
#endif



        // PHASE 3: HAMMING DISTANCE RE-SORTING
#ifdef PHASE_TIMERS
        phase_start = std::chrono::high_resolution_clock::now();
#endif
        
        if (ham && use_bq_pruning && candidate_idx.size() > min_checks) {
            vector<uint64_t> q_code(bq_blocks);
            quantize_vector(querypoints + i * data_dimensionality, data_dimensionality, q_code.data());

            // Bucket tracking optimization with safe Hamming distance
            static thread_local std::vector<std::vector<int>> buckets;
            static thread_local std::vector<int> used_buckets;
            
            if (buckets.size() <= data_dimensionality) {
                buckets.resize(data_dimensionality + 1);
                for(auto& b : buckets) b.reserve(64);
            }
            used_buckets.clear();
            used_buckets.reserve(data_dimensionality + 1);
            
            // Simple scalar loop - process one candidate at a time
            for (size_t j = 0; j < candidate_idx.size(); j++) {
                int idx = candidate_idx[j];
                int dist = hamming_distance(q_code.data(), binary_dataset + (size_t)idx * bq_blocks, bq_blocks);
                if (dist > data_dimensionality) dist = data_dimensionality;
                
                if (buckets[dist].empty()) used_buckets.push_back(dist);
                buckets[dist].push_back(idx);
            }
            
            // Reconstruct candidate_idx from used buckets only
            candidate_idx.clear();
            std::sort(used_buckets.begin(), used_buckets.end());
            for (int d : used_buckets) {
                candidate_idx.insert(candidate_idx.end(), buckets[d].begin(), buckets[d].end());
                buckets[d].clear();
            }
        }
        
#ifdef PHASE_TIMERS
        phase_end = std::chrono::high_resolution_clock::now();
#endif

         // PHASE 4: ADSAMPLING FINAL CHECK
#ifdef PHASE_TIMERS
         phase_start = std::chrono::high_resolution_clock::now();
#endif
          
        priority_queue<pair<float, int>> top_k_heap;
        
        // Patience is now passed in
        int consecutive_failures = 0;
        

        if (min_checks > candidate_idx.size()) min_checks = candidate_idx.size();
        
        for (int j = 0; j < candidate_idx.size(); j++) {
            // Dynamic Early Exit (Patience)
            if (kappa != 0 && consecutive_failures > patience) {
                break;
            }
            
            int idx = candidate_idx[j];
            
            // Prefetch next
            if (j + 6 < candidate_idx.size()) {
                int next_idx = candidate_idx[j + 6];
                __builtin_prefetch(&dataset[next_idx * data_dimensionality], 0, 3);
            }
            
            // Exact L2
            float limit = FLT_MAX;
            if (top_k_heap.size() == k_size) {
                limit = top_k_heap.top().first;
            }

            float dist;
            if (ads) {
                dist = faiss::fvec_L2sqr_avx512_adsampling(querypoints + i * data_dimensionality, dataset + (long)idx * data_dimensionality, data_dimensionality, limit, adsampling_ratios.data(), adsampling_step);
            } else {
                dist = faiss::fvec_L2sqr_avx512_early_exit(querypoints + i * data_dimensionality, dataset + (long)idx * data_dimensionality, data_dimensionality, limit);
            }
            
            if (top_k_heap.size() < k_size) {
                top_k_heap.push({dist, idx});
                consecutive_failures = 0; // Heap not full, effective update
            } else if (dist < top_k_heap.top().first) {
                top_k_heap.pop();
                top_k_heap.push({dist, idx});
                consecutive_failures = 0; // Improved the heap
            } else {
                consecutive_failures++; // candidate was worse than current k-th best
            }
        }


        for (int j = k_size - 1; j >= 0; j--) {
            queryknn_results[i][j] = top_k_heap.top().second;
            top_k_heap.pop();
        }
        
#ifdef PHASE_TIMERS
        phase_end = std::chrono::high_resolution_clock::now();
#endif



        

    }

    gettimeofday(&end_query, NULL);
    query_time = (1000000 * (end_query.tv_sec - start_query.tv_sec) + end_query.tv_usec - start_query.tv_usec);

    // Assigned, not accumulated: the patience sweep calls exec_query many times
    // in one process and each call must report only its own phase times.
    total_voting_time = (long int)(voting_ns / 1000);      // us, summed over threads
    total_traversal_time = (long int)(traversal_ns / 1000);
}



float recall_at_k(int ** queryknn_results, long int ** gt, int query_size,
                  int k, long int dataset_size) {
    long int max_valid_index = dataset_size - 1;
    long int hits = 0;
    for (int i = 0; i < query_size; i++) {
        for (int j = 0; j < k; j++) {
            int res_index = queryknn_results[i][j];
            if (res_index < 0 || res_index > max_valid_index) continue;
            for (int z = 0; z < k; z++) {
                long int gt_index = gt[i][z];
                if (gt_index < 0 || gt_index > max_valid_index) continue;
                if (res_index == gt_index) { hits++; break; }
            }
        }
    }
    return float(hits) / (float)(query_size * k);
}




#ifdef USE_HASHMAP_INDEX
void multi_sequence_vote(FLAT_INDEX_TYPE &indexes, vector<uint8_t> &collision_count, vector<float> &first_half_dists, vector<int> &first_half_idx, vector<float> &second_half_dists, vector<int> &second_half_idx, int collision_num, int kmeans_num_centroid, int subspace_idx, int k_size, int kappa) {
    struct HeapNode {
        float cost;
        int row_idx;
        int col_idx;

        bool operator>(const HeapNode& other) const {
            if (cost != other.cost) {
                return cost > other.cost;
            }
            return row_idx > other.row_idx;
        }
    };

    static thread_local std::vector<HeapNode> pq_vec;
    if (pq_vec.capacity() < 256) {
        pq_vec.reserve(256);
    }
    pq_vec.clear();

    int retrieved_num = 0;
    int cells_visited = 0;
    int next_row_to_activate = 0;

    float cost00 = first_half_dists[first_half_idx[0]] + second_half_dists[second_half_idx[0]];
    
    pq_vec.push_back({cost00, 0, 0});

    std::greater<HeapNode> comp;
    next_row_to_activate = 1;

    while (!pq_vec.empty()) {
        std::pop_heap(pq_vec.begin(), pq_vec.end(), comp);
        HeapNode top = pq_vec.back();
        pq_vec.pop_back();

        int row_idx = top.row_idx; 
        int col_idx = top.col_idx; 

        int c1 = first_half_idx[row_idx];
        int c2 = second_half_idx[col_idx];

        cells_visited++;
        uint8_t weight = 1;

        if (kappa == 1) { 
             weight = (cells_visited <= k_size) ? 2 : 1;
        }

        if (indexes[subspace_idx].find(pair<int, int>(c1, c2)) != indexes[subspace_idx].end()) {
            vector<int>& bucket = indexes[subspace_idx][pair<int, int>(c1, c2)];
            for (int t = 0; t < bucket.size(); t++) {
                collision_count[bucket[t]] += weight;
            }
            retrieved_num += bucket.size();
            if (retrieved_num >= collision_num) {
                break;
            }
        }

        if (col_idx == 0 && row_idx + 1 < kmeans_num_centroid) {
            if (row_idx + 1 == next_row_to_activate) {
                 float next_row_cost = first_half_dists[first_half_idx[row_idx + 1]] + second_half_dists[second_half_idx[0]];
                 pq_vec.push_back({next_row_cost, row_idx + 1, 0});
                 std::push_heap(pq_vec.begin(), pq_vec.end(), comp);
                 next_row_to_activate++;
            }
        }

        if (col_idx + 1 < kmeans_num_centroid) {
            float next_col_cost = first_half_dists[first_half_idx[row_idx]] + second_half_dists[second_half_idx[col_idx + 1]];
            pq_vec.push_back({next_col_cost, row_idx, col_idx + 1});
            std::push_heap(pq_vec.begin(), pq_vec.end(), comp);
        }
    }
}
#else
void multi_sequence_vote(FLAT_INDEX_TYPE &indexes, vector<uint8_t> &collision_count, vector<float> &first_half_dists, vector<int> &first_half_idx, vector<float> &second_half_dists, vector<int> &second_half_idx, int collision_num, int kmeans_num_centroid, int subspace_idx, int k_size, int kappa) {
    struct HeapNode {
        float cost;
        int row_idx;
        int col_idx;

        bool operator>(const HeapNode& other) const {
            if (cost != other.cost) {
                return cost > other.cost;
            }
            return row_idx > other.row_idx;
        }
    };

    static thread_local std::vector<HeapNode> pq_vec;
    if (pq_vec.capacity() < 256) {
        pq_vec.reserve(256);
    }
    pq_vec.clear();

    int retrieved_num = 0;
    int cells_visited = 0;
    int next_row_to_activate = 0;

    float cost00 = first_half_dists[first_half_idx[0]] + second_half_dists[second_half_idx[0]];
    
    pq_vec.push_back({cost00, 0, 0});


    const vector<int>& sub_offsets = indexes.offsets[subspace_idx];
    const vector<int>& sub_data = indexes.data[subspace_idx];
    

    std::greater<HeapNode> comp;
    next_row_to_activate = 1;

    while (!pq_vec.empty()) {
        std::pop_heap(pq_vec.begin(), pq_vec.end(), comp);
        HeapNode top = pq_vec.back();
        pq_vec.pop_back();

        float current_cost = top.cost;

        int row_idx = top.row_idx; 
        int col_idx = top.col_idx; 



        int c1 = first_half_idx[row_idx];
        int c2 = second_half_idx[col_idx];
        int flat_idx = c1 * kmeans_num_centroid + c2;

        cells_visited++;
        uint8_t weight = 1;

        if (kappa == 1) { 
             weight = (cells_visited <= k_size) ? 2 : 1;
        }

        int start = sub_offsets[flat_idx];
        int end = sub_offsets[flat_idx + 1];
        int count = end - start;

        if (count > 0) {
            for (int t = start; t < end; t++) {
                collision_count[sub_data[t]] += weight;
            }
            retrieved_num += count;
            if (retrieved_num >= collision_num) {
                break;
            }
        }

        if (col_idx == 0 && row_idx + 1 < kmeans_num_centroid) {
            if (row_idx + 1 == next_row_to_activate) {
                 float next_row_cost = first_half_dists[first_half_idx[row_idx + 1]] + second_half_dists[second_half_idx[0]];
                 pq_vec.push_back({next_row_cost, row_idx + 1, 0});
                 std::push_heap(pq_vec.begin(), pq_vec.end(), comp);
                 next_row_to_activate++;
            }
        }

        if (col_idx + 1 < kmeans_num_centroid) {
            float next_col_cost = first_half_dists[first_half_idx[row_idx]] + second_half_dists[second_half_idx[col_idx + 1]];
            pq_vec.push_back({next_col_cost, row_idx, col_idx + 1});
            std::push_heap(pq_vec.begin(), pq_vec.end(), comp);
        }
    }
}

#endif

void evaluate_recall_and_ratio(float * dataset, float * querypoints, long int dataset_size, int data_dimensionality, int ** queryknn_results, long int ** gt, int query_size, int k_size) {
    int ks[6] = {1, 10, 20, 50, 70, 100};
    
    long int max_valid_index = dataset_size - 1;
    
    for (int k_index = 0; k_index < sizeof(ks) / sizeof(ks[0]); k_index++) {
        int current_k = ks[k_index];
        if (current_k > k_size) {
            break;
        }

        int retrived_data_num = 0;

        for (int i = 0; i < query_size; i++)
        {
            for (int j = 0; j < current_k; j++)
            {
                int res_index = queryknn_results[i][j];
                if (res_index < 0 || res_index > max_valid_index) continue;

                for (int z = 0; z < current_k; z++) {
                    long int gt_index = gt[i][z];
                    if (gt_index < 0 || gt_index > max_valid_index) continue;
                    
                    if (res_index == gt_index) {
                        retrived_data_num++;
                        break;
                    }
                }
            }
        }

        float ratio = 0.0f;
        int valid_comparison_count = 0;
        for (int i = 0; i < query_size; i++)
        {
            for (int j = 0; j < current_k; j++)
            {
                long int gt_index = gt[i][j];
                int res_index = queryknn_results[i][j];
                
                if (gt_index < 0 || gt_index > max_valid_index || res_index < 0 || res_index > max_valid_index) {
                    continue; 
                }
                
                float groundtruth_square_dist = euclidean_distance(querypoints + i * data_dimensionality, dataset + gt_index * data_dimensionality, data_dimensionality);
                float otbained_square_dist = euclidean_distance(querypoints + i * data_dimensionality, dataset + res_index * data_dimensionality, data_dimensionality);
                if (groundtruth_square_dist == 0) {
                    ratio += 1.0f;
                } else {
                    ratio += sqrt(otbained_square_dist) / sqrt(groundtruth_square_dist);
                }
                valid_comparison_count++;
            }
        }

        float recall_value = float(retrived_data_num) / (query_size * current_k);
        float overall_ratio = (valid_comparison_count > 0) ? (ratio / valid_comparison_count) : 0.0f;

        cout << "For k = " << current_k << ", (Recall@k, Ratio@k) = (" << recall_value << ", " << overall_ratio << ")" << endl;
    }
}