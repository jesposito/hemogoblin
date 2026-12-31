# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas
WEIGHT ?= ../eng-gpu/kernels

.PHONY: ptx
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_50 --fmad=false -I$(WEIGHT) kernels/nanomoe.cu -o "$$tmp/nanomoe.ptx"; \
	$(PTXAS) -v -arch=sm_50 "$$tmp/nanomoe.ptx" -o "$$tmp/nanomoe.cubin"; \
	{ echo '/// Embedded PTX from kernels/nanomoe.cu. Refresh with make ptx.'; \
	  echo 'namespace nanomoe_gpu'; \
	  echo 'priv fn nanomoe_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/nanomoe.ptx"; \
	  echo '""") }'; } > "$$tmp/nanomoe_ptx.blood"; \
	cp "$$tmp/nanomoe_ptx.blood" nanomoe_ptx.wip; \
	mv nanomoe_ptx.wip nanomoe_ptx.blood
