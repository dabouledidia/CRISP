#include "index_ops.h"
#include "preprocess_ops.h"

#ifdef USE_HASHMAP_INDEX
void load_indexes(char * index_path, FLAT_INDEX_TYPE &indexes, float * centroids_list, long int dataset_size, int kmeans_dim, int subspace_num, int kmeans_num_centroid) {
    cout << ">>> Loading hash-map index from: " << index_path << endl;

    FILE *ifile_index = fopen(index_path,"rb");
    if (ifile_index == NULL) {
        cout << "File " << index_path << "not found!" << endl;
        exit(-1);
    }
    
    int fread_return = fread(centroids_list, sizeof(float), subspace_num * 2 * kmeans_num_centroid * kmeans_dim, ifile_index);
    if (fread_return == 0) { cerr << "Error reading centroids" << endl; }

    vector<int> assignments_list(subspace_num * 2 * dataset_size);
    fread_return = fread(assignments_list.data(), sizeof(int), subspace_num * 2 * dataset_size, ifile_index);

    for (int i = 0; i < subspace_num; i++) {
        indexes.push_back(unordered_map<pair<int, int>, vector<int>, hash_pair>());
        for (int j = 0; j < dataset_size; j++) {
            indexes[i][pair<int, int>(assignments_list[i * 2 * dataset_size + j], assignments_list[(i * 2 + 1) * dataset_size + j])].push_back(j);
        }
    }
    fclose(ifile_index);
}

void generate_indexes(const std::vector<float> &dataset, FLAT_INDEX_TYPE &indexes, long int dataset_size, float * centroids_list, int kmeans_dim, int subspace_num, int subspace_dimensionality, int data_dimensionality, int kmeans_num_centroid, int kmeans_num_iters, long int &index_time) {
    struct timeval start_index, end_index;
    vector<int> assignments_list(subspace_num * 2 * dataset_size);

    for (int subspace_index = 0; subspace_index < subspace_num; subspace_index++) {
        gettimeofday(&start_index, NULL);

        arma::mat sub_first, sub_second;
        transfer_subspace(dataset, sub_first, sub_second, subspace_index,
                          dataset_size, subspace_dimensionality, data_dimensionality);

        arma::Row<size_t> assignments_first_half;
        arma::mat centroids_first_half;
        mlpack::KMeans<> kmeans_first_half(kmeans_num_iters);
        kmeans_first_half.Cluster(sub_first, kmeans_num_centroid, assignments_first_half, centroids_first_half);

        for (int i = 0; i < kmeans_num_centroid; i++) {
            for (int j = 0; j < kmeans_dim; j++) {
                centroids_list[subspace_index * 2 * kmeans_num_centroid * kmeans_dim + i * kmeans_dim + j] = centroids_first_half(j, i);
            }
        }
        
        #pragma omp parallel for
        for (int i = 0; i < dataset_size; i++) {
            assignments_list[subspace_index * 2 * dataset_size + i] = assignments_first_half(i);
        }

        sub_first.reset();

        arma::Row<size_t> assignments_second_half;
        arma::mat centroids_second_half;
        mlpack::KMeans<> kmeans_second_half(kmeans_num_iters);
        kmeans_second_half.Cluster(sub_second, kmeans_num_centroid, assignments_second_half, centroids_second_half);

        for (int i = 0; i < kmeans_num_centroid; i++) {
            for (int j = 0; j < kmeans_dim; j++) {
                centroids_list[(subspace_index * 2 + 1) * kmeans_num_centroid * kmeans_dim + i * kmeans_dim + j] = centroids_second_half(j, i);
            }
        }

        #pragma omp parallel for
        for (int i = 0; i < dataset_size; i++) {
            assignments_list[(subspace_index * 2 + 1) * dataset_size + i] = assignments_second_half(i);
        }

        unordered_map<pair<int, int>, vector<int>, hash_pair> index;
        for (int i = 0; i < dataset_size; i++) {
            index[pair<int, int>(assignments_list[subspace_index * 2 * dataset_size + i], assignments_list[(subspace_index * 2 + 1) * dataset_size + i])].push_back(i);
        }
        indexes.push_back(index);

        gettimeofday(&end_index, NULL);
        index_time += (1000000 * (end_index.tv_sec - start_index.tv_sec) + end_index.tv_usec - start_index.tv_usec);
    }
}

void save_indexes(char * index_path, FLAT_INDEX_TYPE &indexes, float * centroids_list, long int dataset_size, int kmeans_dim, int subspace_num, int kmeans_num_centroid) {
    vector<int> assignments_list(subspace_num * 2 * dataset_size);
    for (int i = 0; i < subspace_num; i++) {
        for (auto const& pair : indexes[i]) {
            int c1 = pair.first.first;
            int c2 = pair.first.second;
            for (int id : pair.second) {
                assignments_list[i * 2 * dataset_size + id] = c1;
                assignments_list[(i * 2 + 1) * dataset_size + id] = c2;
            }
        }
    }

    FILE *ifile_index = fopen(index_path,"wb");
    fwrite(centroids_list, sizeof(float), subspace_num * 2 * kmeans_num_centroid * kmeans_dim, ifile_index);
    fwrite(assignments_list.data(), sizeof(int), subspace_num * 2 * dataset_size, ifile_index);
    fclose(ifile_index);
    cout << "Finish saving the hash-map index to " << index_path << endl;
}
#else
void load_indexes(char * index_path, FLAT_INDEX_TYPE &indexes, float * centroids_list, long int dataset_size, int kmeans_dim, int subspace_num, int kmeans_num_centroid) {
    cout << ">>> Loading index from: " << index_path << endl;

    FILE *ifile_index;
    ifile_index = fopen(index_path,"rb");
    if (ifile_index == NULL) {
        cout << "File " << index_path << "not found!" << endl;
        exit(-1);
    }
    
    int fread_return;
    fread_return = fread(centroids_list, sizeof(float), subspace_num * 2 * kmeans_num_centroid * kmeans_dim, ifile_index);
    if (fread_return == 0) { cerr << "Error reading centroids" << endl; }

    indexes.data.resize(subspace_num);
    indexes.offsets.resize(subspace_num);

    int num_buckets = kmeans_num_centroid * kmeans_num_centroid;
    for (int i = 0; i < subspace_num; i++) {
        indexes.offsets[i].resize(num_buckets + 1);
        fread_return = fread(indexes.offsets[i].data(), sizeof(int), num_buckets + 1, ifile_index);
        
        indexes.data[i].resize(dataset_size);
        fread_return = fread(indexes.data[i].data(), sizeof(int), dataset_size, ifile_index);
    }

    fclose(ifile_index);
}

void generate_indexes(const std::vector<float> &dataset, FLAT_INDEX_TYPE &indexes, long int dataset_size, float * centroids_list, int kmeans_dim, int subspace_num, int subspace_dimensionality, int data_dimensionality, int kmeans_num_centroid, int kmeans_num_iters, long int &index_time) {
    struct timeval start_index, end_index;

    indexes.data.resize(subspace_num);
    indexes.offsets.resize(subspace_num);
    int num_buckets = kmeans_num_centroid * kmeans_num_centroid;

    for (int subspace_index = 0; subspace_index < subspace_num; subspace_index++) {

        gettimeofday(&start_index, NULL);

        
        arma::mat sub_first, sub_second;
        transfer_subspace(dataset, sub_first, sub_second, subspace_index,
                          dataset_size, subspace_dimensionality, data_dimensionality);

        // IMI first half data clustering
        arma::Row<size_t> assignments_first_half;
        arma::mat centroids_first_half;

        mlpack::KMeans<> kmeans_first_half(kmeans_num_iters);

        kmeans_first_half.Cluster(sub_first, kmeans_num_centroid, assignments_first_half, centroids_first_half);

        
        for (int i = 0; i < kmeans_num_centroid; i++) {
            for (int j = 0; j < kmeans_dim; j++) {
                centroids_list[subspace_index * 2 * kmeans_num_centroid * kmeans_dim + i * kmeans_dim + j] = centroids_first_half(j, i);
            }
        }

        sub_first.reset();

        // IMI second half data clustering

        arma::Row<size_t> assignments_second_half;
        arma::mat centroids_second_half;

        mlpack::KMeans<> kmeans_second_half(kmeans_num_iters);

        kmeans_second_half.Cluster(sub_second, kmeans_num_centroid, assignments_second_half, centroids_second_half);

        
        for (int i = 0; i < kmeans_num_centroid; i++) {
            for (int j = 0; j < kmeans_dim; j++) {
                centroids_list[(subspace_index * 2 + 1) * kmeans_num_centroid * kmeans_dim + i * kmeans_dim + j] = centroids_second_half(j, i);
            }
        }

        indexes.data[subspace_index].resize(dataset_size);
        indexes.offsets[subspace_index].resize(num_buckets + 1);
        
        vector<int> counts(num_buckets, 0);
        
        for (int i = 0; i < dataset_size; i++) {
            int c1 = assignments_first_half(i);
            int c2 = assignments_second_half(i);
            int flat_idx = c1 * kmeans_num_centroid + c2;
            counts[flat_idx]++;
        }

        indexes.offsets[subspace_index][0] = 0;
        for (int b = 0; b < num_buckets; b++) {
            indexes.offsets[subspace_index][b + 1] = indexes.offsets[subspace_index][b] + counts[b];
        }

        vector<int> current_pos = indexes.offsets[subspace_index];
        
        
        for (int i = 0; i < dataset_size; i++) {
            int c1 = assignments_first_half(i);
            int c2 = assignments_second_half(i);
            int flat_idx = c1 * kmeans_num_centroid + c2;
            
            indexes.data[subspace_index][current_pos[flat_idx]] = i;
            current_pos[flat_idx]++;
        }

        gettimeofday(&end_index, NULL);
        index_time += (1000000 * (end_index.tv_sec - start_index.tv_sec) + end_index.tv_usec - start_index.tv_usec);

    }
}

void save_indexes(char * index_path, FLAT_INDEX_TYPE &indexes, float * centroids_list, long int dataset_size, int kmeans_dim, int subspace_num, int kmeans_num_centroid) {
    FILE *ifile_index;
    ifile_index = fopen(index_path,"wb");

    fwrite(centroids_list, sizeof(float), subspace_num * 2 * kmeans_num_centroid * kmeans_dim, ifile_index);

    // Save CSR structure directly
    for(int i = 0; i < subspace_num; ++i) {
        fwrite(indexes.offsets[i].data(), sizeof(int), indexes.offsets[i].size(), ifile_index);
        fwrite(indexes.data[i].data(), sizeof(int), indexes.data[i].size(), ifile_index);
    }

    fclose(ifile_index);

    cout << "Finish saving the index to " << index_path << endl;
}
#endif
