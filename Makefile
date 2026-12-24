CXX := clang++
CC := clang
OBJCXX := clang++

CXXFLAGS := -std=c++20 -O3 -mcpu=apple-m4 -fno-exceptions -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -I./native -I./src
CFLAGS := -std=c11 -O3 -mcpu=apple-m4 -Wall -Wextra -Wno-unused-parameter -I./native
OBJCXXFLAGS := -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -I./native
LDFLAGS := -framework Metal -framework Foundation -lpthread -ldl

BUILD_DIR := build
NATIVE_OBJS := $(BUILD_DIR)/metal_bridge.o $(BUILD_DIR)/rdma_transport.o
METALLIB := $(BUILD_DIR)/glm53_8bit.metallib
METAL_SRC := metal/kernels_glm53_8bit.metal
METAL_HDR := metal/common.metal metal/kernels_r2.metal metal/kernels_r3.metal
HDRS := src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp src/prefix_cache.hpp src/sampler.hpp src/bpe_detok.hpp native/metal_bridge.h native/rdma_transport.h
HAS_METAL := $(shell xcrun -sdk macosx -find metal >/dev/null 2>&1 && echo 1 || echo 0)

.PHONY: all binaries metallib clean

ifeq ($(HAS_METAL),1)
all: binaries metallib
else
all: binaries
endif

binaries: $(BUILD_DIR)/glm53-8bit-test $(BUILD_DIR)/glm53-8bit-http $(BUILD_DIR)/libglm53_8bit_metal.dylib

metallib: $(METALLIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | $(BUILD_DIR)
	$(OBJCXX) $(OBJCXXFLAGS) -c native/metal_bridge.mm -o $@

$(BUILD_DIR)/rdma_transport.o: native/rdma_transport.c native/rdma_transport.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c native/rdma_transport.c -o $@

$(METALLIB): $(METAL_SRC) $(METAL_HDR) | $(BUILD_DIR)
	xcrun -sdk macosx metal -std=metal4.1 -O3 -ffast-math -I./metal -c $(METAL_SRC) -o $(BUILD_DIR)/glm53_8bit.air
	xcrun -sdk macosx metallib $(BUILD_DIR)/glm53_8bit.air -o $@
	rm -f $(BUILD_DIR)/glm53_8bit.air

$(BUILD_DIR)/glm53-8bit-test: src/test_main.cpp $(HDRS) $(NATIVE_OBJS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/test_main.cpp $(NATIVE_OBJS) $(LDFLAGS) -o $@

$(BUILD_DIR)/glm53-8bit-http: src/http_server.cpp $(HDRS) $(NATIVE_OBJS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/http_server.cpp $(NATIVE_OBJS) $(LDFLAGS) -o $@

$(BUILD_DIR)/libglm53_8bit_metal.dylib: src/c_api.cpp $(HDRS) $(NATIVE_OBJS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared -fPIC src/c_api.cpp $(NATIVE_OBJS) $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD_DIR)
