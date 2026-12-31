# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false kernels/q4.cu -o "$$tmp/q4.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/q4.ptx" -o "$$tmp/q4.cubin"; \
	{ echo '/// Embedded PTX from kernels/q4.cu. Refresh with make ptx.'; \
	  echo 'namespace q4_gpu'; \
	  echo 'priv fn q4_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/q4.ptx"; \
	  echo '""") }'; } > "$$tmp/q4_ptx.blood"; \
	cp "$$tmp/q4_ptx.blood" q4_ptx.wip; \
	mv q4_ptx.wip q4_ptx.blood

# Leaves its two intermediate files in OUT.
OUT ?= build
.PHONY: quick
quick:
	mkdir -p $(OUT)
	$(NVCC) --ptx -arch=compute_80 -std=c++17 -I../eng-gpu/kernels kernels/quick.cu -o $(OUT)/quick.ptx
	$(PTXAS) -v -arch=sm_86 $(OUT)/quick.ptx -o $(OUT)/quick.cubin
	{ echo '/// Embedded PTX from kernels/quick.cu, with the tile of eng-gpu/kernels/hgemm.cuh (from exllamav3,'; \
	  echo '/// MIT: see eng-gpu/NOTICE). Refresh with make quick.'; \
	  echo 'namespace q4_gpu'; \
	  echo 'priv fn quick_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' $(OUT)/quick.ptx; \
	  echo '""") }'; } > quick_ptx.wip
	mv quick_ptx.wip quick_ptx.blood
