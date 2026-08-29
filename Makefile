SETTING=-O3 -std=c++17 -larmadillo -lmlpack -fopenmp -fpic -march=native -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512vpopcntdq

SOURCE=$(wildcard ./src/*.cpp)

crisp: clean
	g++ $(SOURCE) -o crisp $(SETTING)


crisp_hashmap:
	rm -rf crisp_hashmap
	g++ -DUSE_HASHMAP_INDEX $(SOURCE) -o crisp_hashmap $(SETTING)

crisp_instrumented:
	rm -rf crisp_instrumented
	g++ -DPHASE_TIMERS $(SOURCE) -o crisp_instrumented $(SETTING)

both: crisp crisp_hashmap

clean:
	rm -rf crisp

clean-all:
	rm -rf crisp crisp_hashmap crisp_instrumented

.PHONY: crisp crisp_hashmap crisp_instrumented both clean clean-all
