# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas
WEIGHT ?= ../eng-gpu/kernels

.PHONY: ptx lookback project tiles
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false -I$(WEIGHT) kernels/nanoattn.cu -o "$$tmp/nanoattn.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/nanoattn.ptx" -o "$$tmp/nanoattn.cubin"; \
	{ echo '/// Embedded PTX from kernels/nanoattn.cu. Refresh with make ptx.'; \
	  echo 'namespace nanoattn_gpu'; \
	  echo 'priv fn nanoattn_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/nanoattn.ptx"; \
	  echo '""") }'; } > "$$tmp/nanoattn_ptx.blood"; \
	cp "$$tmp/nanoattn_ptx.blood" nanoattn_ptx.wip; \
	mv nanoattn_ptx.wip nanoattn_ptx.blood

lookback:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false kernels/lookback.cu -o "$$tmp/lookback.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/lookback.ptx" -o "$$tmp/lookback.cubin"; \
	{ echo '/// Embedded PTX from kernels/lookback.cu. Refresh with make lookback.'; \
	  echo 'namespace nanoattn_gpu'; \
	  echo 'priv fn lookback_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/lookback.ptx"; \
	  echo '""") }'; } > "$$tmp/lookback_ptx.blood"; \
	cp "$$tmp/lookback_ptx.blood" lookback_ptx.wip; \
	mv lookback_ptx.wip lookback_ptx.blood

project:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false -I$(WEIGHT) kernels/project.cu -o "$$tmp/project.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/project.ptx" -o "$$tmp/project.cubin"; \
	{ echo '/// Embedded PTX from kernels/project.cu. Refresh with make project.'; \
	  echo 'namespace nanoattn_gpu'; \
	  echo 'priv fn project_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/project.ptx"; \
	  echo '""") }'; } > "$$tmp/project_ptx.blood"; \
	cp "$$tmp/project_ptx.blood" project_ptx.wip; \
	mv project_ptx.wip project_ptx.blood

tiles:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 --fmad=false -I../eng-q4-ple-gpu/kernels kernels/tiles.cu -o "$$tmp/tiles.ptx"; \
	$(PTXAS) -v -arch=sm_80 "$$tmp/tiles.ptx" -o "$$tmp/tiles.cubin"; \
	{ echo '/// Embedded PTX from kernels/tiles.cu, with the tile of eng-gpu/kernels/hgemm.cuh (from exllamav3, MIT: see eng-gpu/NOTICE). Refresh with make tiles.'; \
	  echo 'namespace nanoattn_gpu'; \
	  echo 'priv fn tiles_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/tiles.ptx"; \
	  echo '""") }'; } > "$$tmp/tiles_ptx.blood"; \
	cp "$$tmp/tiles_ptx.blood" tiles_ptx.wip; \
	mv tiles_ptx.wip tiles_ptx.blood
