# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx bf16-ptx
ptx: bf16-ptx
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

bf16-ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 --fmad=false kernels/bf16.cu -o "$$tmp/bf16.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/bf16.ptx" -o "$$tmp/bf16.cubin"; \
	{ echo '/// Embedded PTX from kernels/bf16.cu, with the tile of eng-gpu/kernels/hgemm.cuh (from exllamav3,'; \
	  echo '/// MIT: see kernels/LICENSE-exllamav3). Refresh with make bf16-ptx.'; \
	  echo 'namespace q4_ple_gpu'; \
	  echo 'priv fn bf16_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$$$$$/g' "$$tmp/bf16.ptx"; \
	  echo '""") }'; } > "$$tmp/bf16_ptx.blood"; \
	cp "$$tmp/bf16_ptx.blood" bf16_ptx.wip; \
	mv bf16_ptx.wip bf16_ptx.blood
