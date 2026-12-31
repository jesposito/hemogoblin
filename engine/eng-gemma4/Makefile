# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx
ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 -I../eng-gpu/kernels kernels/attend.cu -o "$$tmp/attend.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/attend.ptx" -o "$$tmp/attend.cubin"; \
	{ echo '/// Embedded PTX from kernels/attend.cu. Refresh with make ptx.'; \
	  echo 'namespace gemma4'; \
	  echo 'priv fn attend_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/attend.ptx"; \
	  echo '""") }'; } > "$$tmp/attend_ptx.blood"; \
	cp "$$tmp/attend_ptx.blood" attend_ptx.blood
