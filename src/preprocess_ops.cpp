#include "preprocess_ops.h"
#include <vector>
#include <cmath>
#include <random>
#include <omp.h>

void check_file_open(FILE *file, const char *path) {
    if (file == NULL) {
        cout << "File " << path << " not found or could not be opened!" << endl;
        exit(-1);
    }
}

void load_fvecs_data(std::vector<float>& data_flat, const char* path, long int array_size, int expected_dimensionality, const char* label) {
    cout << ">>> Loading " << label << " from: " << path << endl;

    FILE *ifile = fopen(path,"rb");
    check_file_open(ifile, path);

    try {
        data_flat.resize(array_size * expected_dimensionality);
    } catch (const std::bad_alloc& e) {
        cout << "Error: Failed to allocate memory for " << label << ": " << e.what() << endl;
        fclose(ifile);
        exit(-1);
    }

    int read_dim, fread_return;

    for (long int i = 0; i < array_size; i++)
    {
        fread_return = fread(&read_dim, sizeof(int), 1, ifile);
        if (fread_return != 1) {
            cout << "Error reading dimension header for vector " << i << " in " << path << endl;
            exit(-1);
        }

        if (read_dim > expected_dimensionality) {
            cout << "Error: Vector " << i << " in " << path << " has dimension " << read_dim << ", expected <= " << expected_dimensionality << endl;
            exit(-1);
        }

        float* vector_start = &data_flat[i * expected_dimensionality];
        
        fread_return = fread(vector_start, sizeof(float), read_dim, ifile);
        if (fread_return != read_dim) {
             cout << "Error reading vector data for vector " << i << " in " << path << endl;
             exit(-1);
        }

        // Zero-pad the remaining dimensions
        if (read_dim < expected_dimensionality) {
            memset(vector_start + read_dim, 0, (expected_dimensionality - read_dim) * sizeof(float));
        }
    }
    fclose(ifile);
    cout << "Loaded " << array_size << " vectors." << endl;
}

void load_data(std::vector<float>& data_flat, const char* dataset_path, long int dataset_size, int data_dimensionality) {
    load_fvecs_data(data_flat, dataset_path, dataset_size, data_dimensionality, "dataset");
}

void load_query(std::vector<float>& query_flat, const char* query_path, int query_size, int data_dimensionality) {
    load_fvecs_data(query_flat, query_path, query_size, data_dimensionality, "query");
}

void load_groundtruth(long int ** &gt, char * groundtruth_path, int query_size, int k_size) {
    cout << "Loading groundtruth from: " << groundtruth_path << endl;

    FILE *ifile_groundtruth = fopen(groundtruth_path,"rb");
    check_file_open(ifile_groundtruth, groundtruth_path);

    int read_k;
    int fread_return;
    int *temp_indices = new int[k_size];

    gt = new long int*[query_size];
    for (int i = 0; i < query_size; i++)
    {
        fread_return = fread(&read_k, sizeof(int), 1, ifile_groundtruth);
        if (fread_return != 1) {
            cout << "Error reading k-size header for query " << i << endl;
            exit(-1);
        }
        if (read_k != k_size) {
            cout << "Error: k-size for query " << i << " is " << read_k << ", expected " << k_size << endl;
            exit(-1);
        }
        
        fread_return = fread(temp_indices, sizeof(int), k_size, ifile_groundtruth);
        if (fread_return != k_size) {
            cout << "Error reading groundtruth indices for query " << i << endl;
            exit(-1);
        }

        gt[i] = new long int[k_size];
        for (int j = 0; j < k_size; j++) {
            gt[i][j] = (long int)temp_indices[j];
        }
    }

    delete[] temp_indices;
    fclose(ifile_groundtruth);
    cout << "Loaded " << query_size << " ground truth records." << endl;
}

void generate_rotation_matrix(float ** &P, int dim) {
    arma::mat G = arma::randn<arma::mat>(dim, dim);
    arma::mat Q, R;
    arma::qr(Q, R, G);

    P = new float*[dim];
    #pragma omp parallel for
    for (int i = 0; i < dim; i++) {
        P[i] = new float[dim];
        for (int j = 0; j < dim; j++) {
            P[i][j] = Q(j, i);
        }
    }
}

void apply_rotation(std::vector<float>& data, float ** &P, long int data_size, int data_dimensionality) {

    #pragma omp parallel for
    for (int i = 0; i < data_size; i++) {
        std::vector<float> new_vec(data_dimensionality);
        float* data_vec = &data[i * data_dimensionality]; 
        
        for (int j = 0; j < data_dimensionality; j++) {
            float sum = 0;
            float* P_col = P[j]; 

            #pragma omp simd reduction(+:sum)
            for (int k = 0; k < data_dimensionality; k++) {
                sum += data_vec[k] * P_col[k];
            }
            new_vec[j] = sum;
        }
        
        for (int j = 0; j < data_dimensionality; j++) {
            data_vec[j] = new_vec[j];
        }
    }
}

void apply_rotation(float ** &data, float ** &P, long int data_size, int data_dimensionality) {

    #pragma omp parallel for
    for (long int i = 0; i < data_size; i++) {
        std::vector<float> rotated_vector(data_dimensionality);

        for (int j = 0; j < data_dimensionality; j++) {
            float sum = 0.0f;
            const float* data_vec = data[i];
            const float* P_col = P[j];
            
            #pragma omp simd reduction(+:sum)
            for (int k = 0; k < data_dimensionality; k++) {
                sum += data_vec[k] * P_col[k];
            }
            rotated_vector[j] = sum;
        }

        for (int j = 0; j < data_dimensionality; j++) {
            data[i][j] = rotated_vector[j];
        }
    }
}

int next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

// In-place Walsh-Hadamard transform on n elements (n must be a power of 2).
static void fwht_inplace(float* x, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += h << 1) {
            for (int j = i; j < i + h; j++) {
                float u = x[j], v = x[j + h];
                x[j]     = u + v;
                x[j + h] = u - v;
            }
        }
    }
}

void generate_rwht_signs(float* &signs, int dim, int &dim_padded) {
    dim_padded = next_pow2(dim);
    signs = new float[dim_padded];
    std::mt19937 gen(42);
    std::bernoulli_distribution dist(0.5);
    for (int i = 0; i < dim_padded; i++)
        signs[i] = dist(gen) ? 1.0f : -1.0f;
}

void apply_rwht(std::vector<float>& data, const float* signs, long int data_size, int data_dimensionality, int dim_padded) {
    float scale = 1.0f / std::sqrt((float)dim_padded);

    // One reusable scratch buffer per thread instead of one heap allocation
    // per point (data_size can be in the millions).
    std::vector<std::vector<float>> thread_bufs(omp_get_max_threads(), std::vector<float>(dim_padded, 0.0f));

    #pragma omp parallel for
    for (long int i = 0; i < data_size; i++) {
        float* vec = &data[i * data_dimensionality];
        std::vector<float>& buf = thread_bufs[omp_get_thread_num()];

        for (int j = 0; j < data_dimensionality; j++)
            buf[j] = vec[j] * signs[j];
        for (int j = data_dimensionality; j < dim_padded; j++)
            buf[j] = 0.0f; // fwht mixes ALL dim_padded slots, so the padding tail must stay zero

        fwht_inplace(buf.data(), dim_padded);

        for (int j = 0; j < data_dimensionality; j++)
            vec[j] = buf[j] * scale;
    }
}

void transfer_subspace(const std::vector<float> &dataset, arma::mat &first, arma::mat &second, int subspace_index, long int dataset_size, int subspace_dimensionality, int data_dimensionality) {
    int kmeans_dim = subspace_dimensionality / 2;
    first.set_size(kmeans_dim, dataset_size);
    second.set_size(kmeans_dim, dataset_size);

    long int sub_offset = (long int)subspace_index * subspace_dimensionality;
    long int rem1 = data_dimensionality - sub_offset;
    int vk1 = (int)(rem1 <= 0 ? 0 : (rem1 >= kmeans_dim ? kmeans_dim : rem1));
    long int rem2 = data_dimensionality - (sub_offset + kmeans_dim);
    int vk2 = (int)(rem2 <= 0 ? 0 : (rem2 >= kmeans_dim ? kmeans_dim : rem2));

    #pragma omp parallel for
    for (int i = 0; i < dataset_size; i++) {
        long int vec_offset = (long int)i * data_dimensionality;

        for (int k = 0; k < vk1; k++)
            first(k, i) = dataset[vec_offset + sub_offset + k];
        for (int k = vk1; k < kmeans_dim; k++)
            first(k, i) = 0.0f;

        for (int k = 0; k < vk2; k++)
            second(k, i) = dataset[vec_offset + sub_offset + kmeans_dim + k];
        for (int k = vk2; k < kmeans_dim; k++)
            second(k, i) = 0.0f;
    }
}
