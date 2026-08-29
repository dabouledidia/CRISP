#include "distance_ops.h"
#include <malloc.h>
#include "utils.h"
#include "index_ops.h"
#include "query_and_evaluate_ops.h"
#include "preprocess_ops.h"

#include "quantization.h"
#include <unistd.h>
#include <sys/time.h>

#include <sstream>
#include <iomanip>
#include <armadillo>
#include <random>

using namespace std;
using namespace arma;

int main (int argc, char **argv)
{

    static char * dataset_path;
    static char * query_path;
    static char * groundtruth_path;
    static char * index_path;

    static long int dataset_size = 1000000;
    static int query_size = 100;
    static int k_size = 50;

    static int data_dimensionality = 128;
    static int subspace_dimensionality = 16;
    static int subspace_num = 8;
    
    float collision_ratio = 0.1;
    float min_score_factor = 0.35; 

    static int kmeans_num_centroid = 50;
    static int kmeans_num_iters = 2;

    static int load_index = 0;
    static int kappa = 1; // Default to Optimized Mode (1)
    static int use_rwht = 0;


    static char * patience_sweep_arg = NULL;

    static int use_hamming = -1;
    static int use_adsampling = -1;

    static int subcomponent_sweep = 0;

    static int use_bq_flag = -1;

    float rotate_time = 0;
    


    while (1)
    {
        static struct option long_options[] =  {
            {"dataset-path", required_argument, 0, 'a'},
            {"query-path", required_argument, 0, 'b'},
            {"groundtruth-path", required_argument, 0, 'c'},
            {"index-path", required_argument, 0, 'd'},
            {"dataset-size", required_argument, 0, 'e'},
            {"query-size", required_argument, 0, 'f'},
            {"k-size", required_argument, 0, 'g'},
            {"data-dimensionality", required_argument, 0, 'h'},
            {"subspace-dimensionality", required_argument, 0, 'i'},
            {"subspace-num", required_argument, 0, 'j'},
            {"collision-ratio", required_argument, 0, 'l'},
            {"kmeans-num-centroid", required_argument, 0, 'm'},
            {"kmeans-num-iters", required_argument, 0, 'n'},
            {"load-index", no_argument, 0, 'o'},
            {"min-score-factor", required_argument, 0, 'x'}, 
            {"mode", required_argument, 0, 'u'},
            {"use-rwht", no_argument, 0, 'r'},
            {"patience-sweep", required_argument, 0, 'y'},
            {"use-hamming", required_argument, 0, 'H'},
            {"use-adsampling", required_argument, 0, 'A'},
            {"subcomponent-sweep", no_argument, 0, 'S'},
            {"use-bq", required_argument, 0, 'B'},
            {NULL, 0, NULL, 0}
        };

        int option_index = 0;
        int c = getopt_long(argc, argv, "", long_options, &option_index);
        if (c == -1)
            break;
        switch (c)
        {
            case 'a': dataset_path = optarg; break;
            case 'b': query_path = optarg; break;
            case 'c': groundtruth_path = optarg; break;
            case 'd': index_path = optarg; break;
            case 'e': dataset_size = atoi(optarg); break;
            case 'f': query_size = atoi(optarg); break;
            case 'g': k_size = atoi(optarg); break;
            case 'h': data_dimensionality = atoi(optarg); break;
            case 'i': subspace_dimensionality = atoi(optarg); break; 
            case 'j': subspace_num = atoi(optarg); break;
            case 'l': collision_ratio = atof(optarg); break;
            case 'm': kmeans_num_centroid = atoi(optarg); break;
            case 'n': kmeans_num_iters = atoi(optarg); break;
            case 'o': load_index = 1; break;
            case 'x': min_score_factor = atof(optarg); break;
            case 'u': kappa = atoi(optarg); break;
            case 'r': use_rwht = 1; break;
            case 'y': patience_sweep_arg = optarg; break;
            case 'H': use_hamming = atoi(optarg); break;
            case 'A': use_adsampling = atoi(optarg); break;
            case 'S': subcomponent_sweep = 1; break;
            case 'B': use_bq_flag = atoi(optarg); break;
            default: exit(-1);
        }
    }

    int enable_rotation = 0;
    float variance_target = 0.85;
    int rwht_dim_padded_report = 0;


    size_t rotation_footprint_bytes = 0;

    const char* env_var_target = getenv("VARIANCE_TARGET");
    if (env_var_target != nullptr) {
        variance_target = std::atof(env_var_target);
    }

    std::vector<float> dataset_flat;
    load_data(dataset_flat, dataset_path, dataset_size, data_dimensionality);

    std::vector<float> query_flat;
    load_query(query_flat, query_path, query_size, data_dimensionality);

    long int ** gt;
    load_groundtruth(gt, groundtruth_path, query_size, k_size);

    long int dataset_rotate_time = 0;
    long int matrix_gen_time = 0;
    long int pca_time_ms = 0;

    // START TOTAL INDEXING TIMER
    // Includes: Spectral Check, Rotation (optional), Transfer Data (Transformaton), Index Generation (KMeans)
    long int total_indexing_time = 0;
    
    struct timeval start_preprocessing, end_preprocessing;
    gettimeofday(&start_preprocessing, NULL);

    struct timeval start_pca, end_pca;
    gettimeofday(&start_pca, NULL);

    long int sample_size = std::min((long int)(dataset_size * 0.1), 100000L);
    if (sample_size < 1) sample_size = 1;
    

    arma::mat X(data_dimensionality, sample_size);   
    std::vector<long int> indices(dataset_size);
    std::iota(indices.begin(), indices.end(), 0);
    
    std::mt19937 gen(42);

    for (long int i = 0; i < sample_size; ++i) {
        std::uniform_int_distribution<long int> dist(i, dataset_size - 1);
        std::swap(indices[i], indices[dist(gen)]);
    }

    #pragma omp parallel for
    for (long int i = 0; i < sample_size; ++i) {
        long int idx = indices[i];
        for (int d = 0; d < data_dimensionality; ++d) {
            X(d, i) = dataset_flat[idx * data_dimensionality + d];
        }
    }
    
    arma::vec mean_vec = arma::mean(X, 1);
    X.each_col() -= mean_vec;
    
    arma::mat C = (X * X.t()) / (double)(sample_size - 1.0);
    
    arma::vec latent;
    bool ok = arma::eig_sym(latent, C);
    
    if (ok) {
        latent = arma::sort(latent, "descend");
        double total_var = std::max(1e-9, arma::sum(latent));
        
        int k_check = data_dimensionality * 0.20;
        if (k_check < 1) k_check = 1;

        double cumulative_variance = arma::sum(latent.head(k_check));
        double cev = cumulative_variance / total_var;

        if (cev > variance_target) {
            enable_rotation = 1;
        } else {
            enable_rotation = 0;
        }
    } else {
        enable_rotation = 0;
    }
    
    gettimeofday(&end_pca, NULL);
    pca_time_ms = (1000000 * (end_pca.tv_sec - start_pca.tv_sec) + end_pca.tv_usec - start_pca.tv_usec) / 1000;

    if (enable_rotation)
    {
        if (use_rwht) {
            // RWHT path
            float* rwht_signs = NULL;
            int rwht_dim_padded = 0;

            struct timeval tg0, tg1;
            gettimeofday(&tg0, NULL);
            generate_rwht_signs(rwht_signs, data_dimensionality, rwht_dim_padded);
            gettimeofday(&tg1, NULL);
            matrix_gen_time = (1000000 * (tg1.tv_sec - tg0.tv_sec) + tg1.tv_usec - tg0.tv_usec);

            struct timeval t0, t1;
            gettimeofday(&t0, NULL);
            apply_rwht(dataset_flat, rwht_signs, dataset_size, data_dimensionality, rwht_dim_padded);
            gettimeofday(&t1, NULL);
            dataset_rotate_time = (1000000 * (t1.tv_sec - t0.tv_sec) + t1.tv_usec - t0.tv_usec);

            struct timeval tq0, tq1;
            gettimeofday(&tq0, NULL);
            apply_rwht(query_flat, rwht_signs, query_size, data_dimensionality, rwht_dim_padded);
            gettimeofday(&tq1, NULL);
            rotate_time = (1000000 * (tq1.tv_sec - tq0.tv_sec) + tq1.tv_usec - tq0.tv_usec) / 1000.0;

            rwht_dim_padded_report = rwht_dim_padded;
            rotation_footprint_bytes = (size_t)rwht_dim_padded * sizeof(float);
            delete[] rwht_signs;
        } else {
            // Dense random orthogonal rotation path
            float ** P_matrix = NULL;
            struct timeval tg0, tg1;

            gettimeofday(&tg0, NULL);
            generate_rotation_matrix(P_matrix, data_dimensionality);
            gettimeofday(&tg1, NULL);
            matrix_gen_time = (1000000 * (tg1.tv_sec - tg0.tv_sec) + tg1.tv_usec - tg0.tv_usec);

            struct timeval t0, t1;
            gettimeofday(&t0, NULL);
            apply_rotation(dataset_flat, P_matrix, dataset_size, data_dimensionality);
            gettimeofday(&t1, NULL);
            dataset_rotate_time = (1000000 * (t1.tv_sec - t0.tv_sec) + t1.tv_usec - t0.tv_usec);

            struct timeval tq0, tq1;
            gettimeofday(&tq0, NULL);
            apply_rotation(query_flat, P_matrix, query_size, data_dimensionality);
            gettimeofday(&tq1, NULL);
            rotate_time = (1000000 * (tq1.tv_sec - tq0.tv_sec) + tq1.tv_usec - tq0.tv_usec) / 1000.0;

            rotation_footprint_bytes =
                (size_t)data_dimensionality * data_dimensionality * sizeof(float);

            for (int i = 0; i < data_dimensionality; i++)
                delete[] P_matrix[i];
            delete[] P_matrix;
        }
    }
    else {

    }


    gettimeofday(&end_preprocessing, NULL);
    total_indexing_time += (1000000 * (end_preprocessing.tv_sec - start_preprocessing.tv_sec) + end_preprocessing.tv_usec - start_preprocessing.tv_usec);
    
    

    long int index_gen_time = 0;
    
    int kmeans_dim = subspace_dimensionality / 2;


    
    float * centroids_list = new float[subspace_num * 2 * kmeans_num_centroid * kmeans_dim];

    FLAT_INDEX_TYPE indexes;

    if (load_index == 1)
    {
        load_indexes(index_path, indexes,
                     centroids_list,
                     dataset_size, kmeans_dim,
                     subspace_num, kmeans_num_centroid);
    }
    else
    {
        generate_indexes(dataset_flat, indexes, dataset_size,
                    centroids_list,
                    kmeans_dim, subspace_num,
                    subspace_dimensionality, data_dimensionality,
                    kmeans_num_centroid, kmeans_num_iters,
                    index_gen_time);
        
        save_indexes(index_path, indexes, centroids_list,
                     dataset_size, kmeans_dim,
                     subspace_num, kmeans_num_centroid);
       
    }


    long int query_time = 0;

    int collision_num = (int)(collision_ratio * dataset_size);

    int ** queryknn_results = new int*[query_size];
    for (int i = 0; i < query_size; i++)
        queryknn_results[i] = new int[k_size];

    int number_of_threads = omp_get_max_threads();

    bool use_bq_pruning = (use_bq_flag < 0) ? true : (use_bq_flag != 0);
    
    int bq_blocks;
    std::vector<uint64_t> binary_dataset;
    
    if (use_bq_pruning) {
        bq_blocks = get_binary_block_size(data_dimensionality);
        binary_dataset.resize((size_t)dataset_size * bq_blocks);
        
        cout << "Quantizing dataset (" << dataset_size << " vectors, "
             << data_dimensionality << " dims -> " << bq_blocks * 64 << " bits)..." << endl;

        struct timeval start_quant, end_quant;
        gettimeofday(&start_quant, NULL);

        #pragma omp parallel for
        for (size_t i = 0; i < dataset_size; ++i) {
            quantize_vector(dataset_flat.data() + i * data_dimensionality, 
                                 data_dimensionality,
                                 binary_dataset.data() + i * bq_blocks);
        }
        
        gettimeofday(&end_quant, NULL);
        total_indexing_time += (1000000 * (end_quant.tv_sec - start_quant.tv_sec) + end_quant.tv_usec - start_quant.tv_usec);
    } else {
        bq_blocks = 0;
    }
    
    int patience_factor = 15;
    const char* env_patience_factor = getenv("PATIENCE_FACTOR");
    if (env_patience_factor != nullptr) {
        patience_factor = std::atoi(env_patience_factor);
    }
    int patience = k_size * patience_factor;

    std::vector<int> patience_sweep;
    if (patience_sweep_arg != NULL) {
        std::stringstream ss(patience_sweep_arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) patience_sweep.push_back(std::atoi(tok.c_str()));
        }
    }

    cout << "Peak Construction Memory (RSS): " << getPeakRSS() / 1000000 << "MB" << endl;
    malloc_trim(0);
    cout << "Search Phase Memory (RSS): " << getCurrentRSS() / 1000000 << "MB" << endl;

    if (kappa != 0) {
        gen_adsampling_ratios(data_dimensionality);
    }
    int threshold = (int)(subspace_num * min_score_factor);
    if (threshold < 1) threshold = 1;
    int min_checks = k_size * 10;
    



    if (!patience_sweep.empty()) {

        std::vector<std::pair<int,int>> arms;
        if (subcomponent_sweep) {
            arms = {{1,1}, {1,0}, {0,1}, {0,0}};
        } else {
            arms.push_back(std::make_pair(use_hamming, use_adsampling));
        }

        cout << "# SWEEP columns: ham ads factor recall@k qtime_ms "
                "voting_us traversal_us" << endl;
        for (size_t A = 0; A < arms.size(); A++) {
        for (size_t v = 0; v < patience_sweep.size(); v++) {
            int sweep_patience = k_size * patience_sweep[v];
            {
                long int sweep_query_time = 0;
                exec_query(dataset_flat.data(), binary_dataset.data(), queryknn_results,
                          dataset_size, data_dimensionality,
                          query_size, k_size, query_flat.data(),
                          indexes, centroids_list,
                          subspace_num, subspace_dimensionality,
                          kmeans_num_centroid, kmeans_dim,
                          collision_num, number_of_threads,
                          sweep_query_time, min_score_factor, kappa, sweep_patience,
                          use_bq_pruning, bq_blocks, threshold, min_checks,
                          arms[A].first, arms[A].second);

                float rec = recall_at_k(queryknn_results, gt, query_size,
                                        k_size, dataset_size);

                cout << "SWEEP " << arms[A].first << " " << arms[A].second
                     << " " << patience_sweep[v] << " "
                     << std::fixed << std::setprecision(6) << rec << " "
                     << std::setprecision(6)
                     << (sweep_query_time / (double)query_size / 1000.0) << " "
                     << total_voting_time << " " << total_traversal_time
                     << std::defaultfloat << endl;
            }
        }
        }
        return 0;
    }

    exec_query(dataset_flat.data(), binary_dataset.data(), queryknn_results,
              dataset_size, data_dimensionality,
              query_size, k_size, query_flat.data(),
              indexes, centroids_list,
              subspace_num, subspace_dimensionality,
              kmeans_num_centroid, kmeans_dim,
              collision_num, number_of_threads,
              query_time, min_score_factor, kappa, patience, use_bq_pruning,
              bq_blocks, threshold, min_checks, use_hamming, use_adsampling);


    cout << "Peak Memory: " << getPeakRSS() / 1000000 << "MB" << endl;
#ifdef PHASE_TIMERS
    cout << "Phase 1 voting time (us, summed over threads): " << total_voting_time
         << ", of which index traversal: " << total_traversal_time << endl;
#endif

    if (!load_index) {
        total_indexing_time += index_gen_time;
        cout << "The indexing time is (including rotation, transformation, quantization): "
             << total_indexing_time / 1000.0 << "ms." << endl;
        cout << "PCA heuristic check time: " << pca_time_ms << " ms." << endl;
        if (enable_rotation) {
            if (use_rwht) {
                cout << "RWHT: D=" << data_dimensionality << " padded to D'=" << rwht_dim_padded_report << endl;
            }
            cout << "Rotation matrix generation time: " << matrix_gen_time / 1000.0 << "ms." << endl;
            cout << "Dataset rotation application time: " << dataset_rotate_time / 1000.0 << "ms." << endl;
            cout << "Total rotation overhead (gen+apply): " << (matrix_gen_time + dataset_rotate_time) / 1000.0 << "ms." << endl;
        }
    }


    size_t fp_postings  = index_footprint_bytes(indexes);
    size_t fp_centroids = (size_t)subspace_num * 2 * kmeans_num_centroid
                          * kmeans_dim * sizeof(float);
    size_t fp_bq        = use_bq_pruning
                          ? (size_t)dataset_size * bq_blocks * sizeof(uint64_t)
                          : 0;
    size_t fp_rotation  = rotation_footprint_bytes;

    size_t index_size_bytes = fp_postings + fp_centroids + fp_bq + fp_rotation;

    cout << "Index footprint breakdown (MB): postings+offsets "
         << fp_postings / 1e6 << ", centroids " << fp_centroids / 1e6
         << ", bq_codes " << fp_bq / 1e6
         << ", rotation " << fp_rotation / 1e6 << endl;
    cout << "The indexing footprint is: "
         << index_size_bytes / 1e6
         << "MB" << endl;

    if (enable_rotation)
    {
        cout << "The total query rotation time is: "
             << rotate_time << "ms ("
             << rotate_time / query_size << "ms per query)." << endl;

        cout << "The average query time (search only) is: "
             << query_time / query_size / 1000.0 << "ms." << endl;

        cout << "The overall avg query time (including rotation) is: "
             << (query_time/1000.0 + rotate_time) / query_size
             << "ms." << endl;
    }
    else
    {
        cout << "The average query time is "
             << query_time / query_size / 1000.0 << "ms." << endl;
    }
    
    evaluate_recall_and_ratio(dataset_flat.data(), query_flat.data(),
                     dataset_size, data_dimensionality, queryknn_results,
                     gt, query_size, k_size);
}