# ===========================================================================
# experimental4 — Octree CUDA con la lógica de mallado inicial de MixedOcTree
# ===========================================================================

NVCC       := nvcc
CXX        := g++

ARCH       ?= sm_89
# --fmad=false: sin contracción a FMA, para reproducir bit a bit la aritmética
# en doble precisión de MixedOcTree (compilado en CPU sin FMA).
NVCC_FLAGS := -arch=$(ARCH) -O3 -std=c++17 --fmad=false -Xcompiler -ffp-contract=off

SRC_DIR    := src
BUILD_DIR  := build
OUT_DIR    := output
TARGET     := octree_mixed
COMPARE    := $(BUILD_DIR)/compare_oct

# Referencia: MixedOcTree original (submódulo), compilado fuera de su carpeta.
REF_SRC    := ../external/MixedOcTree/src
REF_DIR    := $(BUILD_DIR)/ref
REF_BIN    := $(REF_DIR)/mesher_roi
REF_FLAGS  := -O3 -std=c++11 -w
# Misma lista de fuentes que SOURCE_FILES en su CMakeLists.txt.
REF_NAMES  := Main MeshPoint Point3D TriMesh Octant OctreeEdge EdgeInfo \
    HexRotation SurfTemplate1 SurfTemplate2 SurfTemplate3 SurfTemplate4 \
    SurfTemplate5 SurfTemplate6 SurfTemplate7 \
    Mesher GridMesher TransitionPoint PatternFactory TransitionTemplate \
    TransitionCube SurfPair SurfEdge SurfEdgeContainer SurfTriangle \
    RefinementRegion RefinementCubeRegion RefinementSurfaceRegion \
    RefinementInputSurfaceRegion RefinementAllRegion \
    FaceDiagonal SurfPrism SurfPyramid SurfHexahedron SurfTetrahedron \
    SurfaceEdge GeometricTransform Face FaceContainer \
    Visitors/Visitor Visitors/SplitVisitor Visitors/EdgeVisitor \
    Visitors/IntersectionsVisitor Visitors/OneIrregularVisitor \
    Visitors/TransitionPatternVisitor Visitors/SurfaceTemplatesVisitor \
    Visitors/RemoveSubElementsVisitor
REF_OBJS   := $(addprefix $(REF_DIR)/,$(addsuffix .o,$(REF_NAMES)))

LEVEL ?= 5
MDL   ?= ../cortex.mdl
MODE  ?= adaptive
QUIET ?= 0
VTK   ?= 0

RUN_OPTS :=
ifeq ($(MODE),adaptive)
RUN_OPTS += --adaptive
else ifeq ($(MODE),uniform)
RUN_OPTS += --uniform
else
$(error MODE invalido: '$(MODE)'. Usa MODE=adaptive o MODE=uniform)
endif
ifeq ($(QUIET),1)
RUN_OPTS += --quiet
endif
ifeq ($(VTK),1)
RUN_OPTS += --vtk $(OUT_DIR)/octree_mixed_$(MODE)_level_$(LEVEL).vtk
endif

.PHONY: all ref run comparar clean help

all: $(TARGET) $(COMPARE)

$(TARGET): $(BUILD_DIR)/main.o $(BUILD_DIR)/octree_mixed.o $(BUILD_DIR)/host.o
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu $(SRC_DIR)/geom.cuh $(SRC_DIR)/common.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/host.o: $(SRC_DIR)/host.cpp $(SRC_DIR)/geom.cuh $(SRC_DIR)/common.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -x cu -c $< -o $@

$(COMPARE): tests/compare_oct.cpp | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -o $@ $<

ref: $(REF_BIN)

$(REF_BIN): $(REF_OBJS)
	$(CXX) $(REF_FLAGS) -o $@ $^

$(REF_DIR)/%.o: $(REF_SRC)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(REF_FLAGS) -c $< -o $@

$(BUILD_DIR) $(OUT_DIR):
	mkdir -p $@

run: $(TARGET) | $(OUT_DIR)
	./$(TARGET) $(LEVEL) $(MDL) $(RUN_OPTS)

# Compila ambos, los ejecuta con la misma entrada y compara las hojas 1 a 1.
comparar: all ref | $(OUT_DIR)
	./comparar.sh $(LEVEL) $(MODE) $(MDL)

clean:
	rm -rf $(BUILD_DIR) $(TARGET) $(OUT_DIR)

help:
	@echo "make              compila octree_mixed y el comparador"
	@echo "make ref          compila MixedOcTree original en build/ref"
	@echo "make run          LEVEL=N MODE=adaptive|uniform [QUIET=1] [VTK=1] [MDL=...]"
	@echo "make comparar     LEVEL=N MODE=adaptive|uniform [MDL=...]"
	@echo "make clean"
	@echo "ARCH=sm_XX        arquitectura CUDA (default sm_89)"
