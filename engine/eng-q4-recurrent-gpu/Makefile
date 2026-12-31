# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx
ptx:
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
