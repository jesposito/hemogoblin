# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false kernels/ple.cu -o "$$tmp/ple.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/ple.ptx" -o "$$tmp/ple.cubin"; \
	{ echo '/// Embedded PTX from kernels/ple.cu. Refresh with make ptx.'; \
	  echo 'namespace q4_ple_gpu'; \
	  echo 'priv fn ple_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/ple.ptx"; \
	  echo '""") }'; } > "$$tmp/ple_ptx.blood"; \
	cp "$$tmp/ple_ptx.blood" ple_ptx.wip; \
	mv ple_ptx.wip ple_ptx.blood
