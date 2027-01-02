# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	for name in block fast; do \
	  arch=50; flags="--fmad=false $(if $(filter 1,$(REFERENCE_DOT)),-DHEMO_REFERENCE_DOT)"; \
	  if test "$$name" = fast; then arch=80; flags=; fi; \
	  $(NVCC) --ptx -arch=compute_$$arch $$flags kernels/$$name.cu -o "$$tmp/kernel.ptx"; \
	  $(PTXAS) -arch=sm_$$arch "$$tmp/kernel.ptx" -o "$$tmp/kernel.cubin"; \
	  { echo "/// Embedded PTX from kernels/$$name.cu. Refresh with make ptx."; \
	    echo 'namespace eng_gpu'; \
	    echo "priv fn $${name}_ptx() -> std.ffi.CStr { std.ffi.cstr_static(\"\"\""; \
	    sed -e 's/[$$]/$$$$/g' "$$tmp/kernel.ptx"; \
	    echo '""") }'; } > "$$tmp/kernel.blood"; \
	  cp "$$tmp/kernel.blood" driver/$${name}_ptx.wip; \
	  mv driver/$${name}_ptx.wip driver/$${name}_ptx.blood; \
	done

LLAMA_DIR ?= llama.cpp
.PHONY: upstream
upstream:
	NVCC="$(NVCC)" PTXAS="$(PTXAS)" python3 kernels/upstream.py "$(LLAMA_DIR)"

.PHONY: routed
routed:
	NVCC="$(NVCC)" PTXAS="$(PTXAS)" python3 kernels/upstream.py "$(LLAMA_DIR)" routed

.PHONY: expert_mv
expert_mv:
	NVCC="$(NVCC)" PTXAS="$(PTXAS)" python3 kernels/upstream.py "$(LLAMA_DIR)" expert_mv

# Needs a tree which has b13707.
.PHONY: single
single:
	NVCC="$(NVCC)" PTXAS="$(PTXAS)" python3 kernels/upstream.py "$(LLAMA_DIR)" single

# Needs a tree which has b13707.
.PHONY: few
few:
	NVCC="$(NVCC)" PTXAS="$(PTXAS)" python3 kernels/upstream.py "$(LLAMA_DIR)" few

.PHONY: topk
topk:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false kernels/topk.cu -o "$$tmp/kernel.ptx"; \
	$(PTXAS) -arch=sm_50 "$$tmp/kernel.ptx" -o "$$tmp/kernel.cubin"; \
	{ echo "/// Embedded PTX from kernels/topk.cu. Refresh with make topk."; \
	  echo 'namespace eng_gpu'; \
	  echo 'priv fn topk_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/kernel.ptx"; \
	  echo '""") }'; } > "$$tmp/kernel.blood"; \
	mv "$$tmp/kernel.blood" driver/topk_ptx.blood

.PHONY: norm-pack
norm-pack:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 kernels/norm_pack.cu -o "$$tmp/kernel.ptx"; \
	$(PTXAS) -arch=sm_80 "$$tmp/kernel.ptx" -o "$$tmp/kernel.cubin"; \
	{ echo "/// Embedded PTX from kernels/norm_pack.cu. Refresh with make norm-pack."; \
	  echo 'namespace eng_gpu'; \
	  echo 'priv fn norm_pack_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/kernel.ptx"; \
	  echo '""") }'; } > "$$tmp/kernel.blood"; \
	mv "$$tmp/kernel.blood" driver/norm_pack_ptx.blood

.PHONY: plain-rows
plain-rows:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false kernels/plain_rows.cu -o "$$tmp/kernel.ptx"; \
	$(PTXAS) -arch=sm_50 "$$tmp/kernel.ptx" -o "$$tmp/kernel.cubin"; \
	{ echo "/// Embedded PTX from kernels/plain_rows.cu. Refresh with make plain-rows."; \
	  echo 'namespace eng_gpu'; \
	  echo 'priv fn plain_rows_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/kernel.ptx"; \
	  echo '""") }'; } > "$$tmp/kernel.blood"; \
	mv "$$tmp/kernel.blood" driver/plain_rows_ptx.blood
