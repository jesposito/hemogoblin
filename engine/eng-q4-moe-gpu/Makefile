# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas
WEIGHT ?= ../eng-gpu/kernels
OUT ?= one

.PHONY: ptx one more router
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false -I$(WEIGHT) kernels/q4moe.cu -o "$$tmp/q4moe.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/q4moe.ptx" -o "$$tmp/q4moe.cubin"; \
	{ echo '/// Embedded PTX from kernels/q4moe.cu. Refresh with make ptx.'; \
	  echo 'namespace q4moe_gpu'; \
	  echo 'priv fn q4moe_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/q4moe.ptx"; \
	  echo '""") }'; } > "$$tmp/q4moe_ptx.blood"; \
	cp "$$tmp/q4moe_ptx.blood" q4moe_ptx.wip; \
	mv q4moe_ptx.wip q4moe_ptx.blood

# LLAMA is a llama.cpp checkout at the revision named in kernels/one.cu.
one:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 -std=c++17 -I$(LLAMA)/ggml/include -I$(LLAMA)/ggml/src -I$(LLAMA)/ggml/src/ggml-cuda \
	  $(DEFINE) kernels/one.cu -o "$$tmp/one.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/one.ptx" -o "$$tmp/one.cubin"; \
	{ sed -n 1,4p one_ptx.blood | sed 's/one_ptx/$(OUT)_ptx/'; sed -e 's/[$$]/$$$$/g' "$$tmp/one.ptx"; echo; echo '""") }'; } > $(OUT)_ptx.wip; \
	mv $(OUT)_ptx.wip $(OUT)_ptx.blood

# The same source's kernels for the less common expert formats.
more:
	$(MAKE) one DEFINE=-DMORE OUT=more

router:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 kernels/router.cu -o "$$tmp/router.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/router.ptx" -o "$$tmp/router.cubin"; \
	{ echo '/// Embedded PTX from kernels/router.cu. Refresh with make router.'; \
	  echo 'namespace q4moe_gpu'; \
	  echo 'priv fn router_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/router.ptx"; \
	  echo '""") }'; } > router_ptx.wip; \
	mv router_ptx.wip router_ptx.blood
