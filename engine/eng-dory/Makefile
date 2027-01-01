# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 kernels/dory.cu -o "$$tmp/dory.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/dory.ptx" -o "$$tmp/dory.cubin"; \
	{ echo '/// Embedded PTX from kernels/dory.cu. Refresh with make ptx.'; \
	  echo 'namespace dory'; \
	  echo 'priv fn dory_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/dory.ptx"; \
	  echo '""") }'; } > "$$tmp/dory_ptx.blood"; \
	cp "$$tmp/dory_ptx.blood" dory_ptx.blood
