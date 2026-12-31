# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false -I../eng-q4-recurrent-gpu/kernels kernels/gdp.cu -o "$$tmp/gdp.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/gdp.ptx" -o "$$tmp/gdp.cubin"; \
	{ echo '/// Embedded PTX from kernels/gdp.cu. Refresh with make ptx.'; \
	  echo 'namespace nano_delta_gpu'; \
	  echo 'priv fn gdp_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/gdp.ptx"; \
	  echo '""") }'; } > "$$tmp/gdp_ptx.blood"; \
	cp "$$tmp/gdp_ptx.blood" gdp_ptx.wip; \
	mv gdp_ptx.wip gdp_ptx.blood
