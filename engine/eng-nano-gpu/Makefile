# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false kernels/nano.cu -o "$$tmp/nano.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/nano.ptx" -o "$$tmp/nano.cubin"; \
	{ echo '/// Embedded PTX from kernels/nano.cu. Refresh with make ptx.'; \
	  echo 'namespace nano_gpu'; \
	  echo 'priv fn nano_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/nano.ptx"; \
	  echo '""") }'; } > "$$tmp/nano_ptx.blood"; \
	cp "$$tmp/nano_ptx.blood" nano_ptx.wip; \
	mv nano_ptx.wip nano_ptx.blood
