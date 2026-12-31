# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas
WEIGHT ?= ../eng-gpu/kernels

.PHONY: ptx
ptx:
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
