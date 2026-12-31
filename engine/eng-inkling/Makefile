# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 kernels/inkling.cu -o "$$tmp/inkling.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/inkling.ptx" -o "$$tmp/inkling.cubin"; \
	{ echo '/// Embedded PTX from kernels/inkling.cu. Refresh with make ptx.'; \
	  echo 'namespace inkling'; \
	  echo 'priv fn inkling_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/inkling.ptx"; \
	  echo '""") }'; } > "$$tmp/inkling_ptx.blood"; \
	cp "$$tmp/inkling_ptx.blood" inkling_ptx.blood
