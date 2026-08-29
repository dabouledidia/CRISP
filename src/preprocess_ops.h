#pragma once
#include <iostream>
#include <armadillo>
#include <getopt.h>

using namespace std;

void load_data(std::vector<float>& data_flat, const char* dataset_path, long int dataset_size, int data_dimensionality);
void load_query(std::vector<float>& query_flat, const char* query_path, int query_size, int data_dimensionality);
void load_groundtruth(long int ** &gt, char * groundtruth_path, int query_size, int k_size);

void generate_rotation_matrix(float ** &P, int dim);
void apply_rotation(std::vector<float>& data, float ** &P, long int data_size, int data_dimensionality);
void apply_rotation(float ** &data, float ** &P, long int data_size, int data_dimensionality);

void transfer_subspace(const std::vector<float> &dataset, arma::mat &first, arma::mat &second, int subspace_index, long int dataset_size, int subspace_dimensionality, int data_dimensionality);

int next_pow2(int n);
void generate_rwht_signs(float* &signs, int dim, int &dim_padded);
void apply_rwht(std::vector<float>& data, const float* signs, long int data_size, int data_dimensionality, int dim_padded);