# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas
WEIGHT ?= ../eng-gpu/kernels

.PHONY: ptx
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
