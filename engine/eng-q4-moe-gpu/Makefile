# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas
WEIGHT ?= ../eng-gpu/kernels

.PHONY: ptx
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
