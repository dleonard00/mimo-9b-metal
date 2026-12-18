CXX := clang++
OBJCXX := clang++
CXXFLAGS := -O3 -std=c++20 -arch arm64 -I native -I src
OBJCXXFLAGS := -O3 -std=c++20 -fobjc-arc -arch arm64 -I native -I src
LDFLAGS := -lpthread -framework Metal -framework Foundation -framework Accelerate

all: build/mimo9b-test build/libmimo9b_metal.dylib

build:
	mkdir -p build

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -c native/metal_bridge.mm -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/test_main.cpp -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -fPIC -c src/c_api.cpp -o $@

build/mimo9b-test: build/test_main.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

build/libmimo9b_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) -shared $^ $(LDFLAGS) -o $@

clean:
	rm -rf build
