# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	for name in block fast; do \
	  arch=50; flags=--fmad=false; \
	  if test "$$name" = fast; then arch=80; flags=; fi; \
	  $(NVCC) --ptx -arch=compute_$$arch $$flags kernels/$$name.cu -o "$$tmp/kernel.ptx"; \
	  $(PTXAS) -arch=sm_$$arch "$$tmp/kernel.ptx" -o "$$tmp/kernel.cubin"; \
	  { echo "/// Embedded PTX from kernels/$$name.cu. Refresh with make ptx."; \
	    echo 'namespace eng_gpu'; \
	    echo "priv fn $${name}_ptx() -> std.ffi.CStr { std.ffi.cstr_static(\"\"\""; \
	    sed -e 's/[$$]/$$$$/g' "$$tmp/kernel.ptx"; \
	    echo '""") }'; } > "$$tmp/kernel.blood"; \
	  cp "$$tmp/kernel.blood" driver/$${name}_ptx.wip; \
	  mv driver/$${name}_ptx.wip driver/$${name}_ptx.blood; \
	done
