# Offline regeneration only. Normal builds use the embedded PTX.
NVCC ?= nvcc
PTXAS ?= ptxas

.PHONY: ptx rule-ptx
ptx: rule-ptx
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

rule-ptx:
	@set -eu; tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(NVCC) --ptx -arch=compute_80 --fmad=false -I../eng-q4-recurrent-gpu/kernels kernels/rule.cu -o "$$tmp/rule.ptx"; \
	$(PTXAS) -v -arch=sm_86 "$$tmp/rule.ptx" -o "$$tmp/rule.cubin"; \
	{ echo '/// Embedded PTX from kernels/rule.cu. Refresh with make rule-ptx.'; \
	  echo 'namespace nano_delta_gpu'; \
	  echo 'priv fn rule_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""'; \
	  sed -e 's/[$$]/$$$$/g' "$$tmp/rule.ptx"; \
	  echo '""") }'; } > "$$tmp/rule_ptx.blood"; \
	cp "$$tmp/rule_ptx.blood" rule_ptx.wip; \
	mv rule_ptx.wip rule_ptx.blood
