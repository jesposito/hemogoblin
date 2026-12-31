# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx chunk-ptx
ptx: chunk-ptx
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false kernels/delta.cu -o "$$tmp/delta.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/delta.ptx" -o "$$tmp/delta.cubin"; \
	{ echo '/// Embedded PTX from kernels/delta.cu. Refresh with make ptx.'; \
	  echo 'namespace recurrent_gpu'; \
	  echo 'priv fn delta_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/delta.ptx"; \
	  echo '""") }'; } > "$$tmp/delta_ptx.blood"; \
	cp "$$tmp/delta_ptx.blood" delta_ptx.wip; \
	mv delta_ptx.wip delta_ptx.blood

chunk-ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 --fmad=false kernels/chunk.cu -o "$$tmp/chunk.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/chunk.ptx" -o "$$tmp/chunk.cubin"; \
	{ echo 'namespace recurrent_gpu'; \
	  echo 'priv fn chunk_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$$$$$/g' "$$tmp/chunk.ptx"; \
	  echo '""") }'; } > "$$tmp/chunk_ptx.blood"; \
	cp "$$tmp/chunk_ptx.blood" chunk_ptx.wip; \
	mv chunk_ptx.wip chunk_ptx.blood
