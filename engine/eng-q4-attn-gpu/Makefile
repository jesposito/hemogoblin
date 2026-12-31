# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas
WEIGHT ?= ../eng-gpu/kernels

.PHONY: ptx fast-ptx dense-ptx index-ptx
ptx: fast-ptx dense-ptx index-ptx
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false -I$(WEIGHT) kernels/attn.cu -o "$$tmp/attn.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/attn.ptx" -o "$$tmp/attn.cubin"; \
	{ echo '/// Embedded PTX from kernels/attn.cu. Refresh with make ptx.'; \
	  echo 'namespace q4_attn_gpu'; \
	  echo 'priv fn attn_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/attn.ptx"; \
	  echo '""") }'; } > "$$tmp/attn_ptx.blood"; \
	cp "$$tmp/attn_ptx.blood" attn_ptx.wip; \
	mv attn_ptx.wip attn_ptx.blood

fast-ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 --fmad=false -I$(WEIGHT) kernels/fast_attend.cu -o "$$tmp/attn.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/attn.ptx" -o "$$tmp/attn.cubin"; \
	{ echo 'namespace q4_attn_gpu'; \
	  echo 'priv fn fast_attn_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$$$$$/g' "$$tmp/attn.ptx"; \
	  echo '""") }'; } > "$$tmp/fast_attn_ptx.blood"; \
	cp "$$tmp/fast_attn_ptx.blood" fast_attn_ptx.wip; \
	mv fast_attn_ptx.wip fast_attn_ptx.blood

dense-ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 -I$(WEIGHT) kernels/dense.cu -o "$$tmp/attn.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/attn.ptx" -o "$$tmp/attn.cubin"; \
	{ echo 'namespace q4_attn_gpu'; \
	  echo 'priv fn dense_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$$$$$/g' "$$tmp/attn.ptx"; \
	  echo '""") }'; } > "$$tmp/dense_ptx.blood"; \
	cp "$$tmp/dense_ptx.blood" dense_ptx.wip; \
	mv dense_ptx.wip dense_ptx.blood

index-ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 --fmad=false -I$(WEIGHT) kernels/index.cu -o "$$tmp/index.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/index.ptx" -o "$$tmp/index.cubin"; \
	{ echo '/// Embedded PTX from kernels/index.cu, with the tile of eng-gpu/kernels/hgemm.cuh (from exllamav3,'; \
	  echo '/// MIT: see eng-gpu/NOTICE). Refresh with make index-ptx.'; \
	  echo 'namespace q4_attn_gpu'; \
	  echo 'priv fn index_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$$$$$/g' "$$tmp/index.ptx"; \
	  echo '""") }'; } > "$$tmp/index_ptx.blood"; \
	cp "$$tmp/index_ptx.blood" index_ptx.wip; \
	mv index_ptx.wip index_ptx.blood
