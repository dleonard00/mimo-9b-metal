CXX := clang++
OBJCXX := clang++
METAL := xcrun -sdk macosx metal
METALLIB := xcrun -sdk macosx metallib
CXXFLAGS := -O3 -std=c++20 -arch arm64 -I native -I src -I include
OBJCXXFLAGS := -O3 -std=c++20 -fobjc-arc -arch arm64 -I native -I src
METALFLAGS := -std=metal4.1 -O3 -ffast-math -I metal
LDFLAGS := -lpthread -framework Metal -framework Foundation -framework Accelerate

all: test dylib http
test: build/mimo9b-test
dylib: build/libmimo9b_metal.dylib
http: build/mimo9b-http
metallib: build/mimo9b.metallib

build:
	mkdir -p build

build/kernels_mimo9b.air: metal/kernels_mimo9b.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_mimo9b.metal -o $@

build/mimo9b.metallib: build/kernels_mimo9b.air
	$(METALLIB) $< -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -fPIC -c native/metal_bridge.mm -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/test_main.cpp -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -fPIC -c src/c_api.cpp -o $@

build/http_server.o: src/http_server.cpp src/engine.hpp src/bpe_detok.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h include/mm_sidecar_client.hpp | build
	$(CXX) $(CXXFLAGS) -c src/http_server.cpp -o $@

build/mimo9b-test: build/test_main.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

build/libmimo9b_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) -shared $^ $(LDFLAGS) -o $@

build/mimo9b-http: build/http_server.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build
