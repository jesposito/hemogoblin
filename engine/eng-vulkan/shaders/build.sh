#!/bin/sh
# Rebuild the SPIR-V from the llama.cpp sources beside this script, unmodified.
# The defines are the ones vulkan-shaders-gen.cpp passes for mul_mat_vec_q4_k_f32_f32.
# Needs glslangValidator (glslc takes the same -D and -I flags and needs no -P line).
set -eu
cd "$(dirname "$0")"
glslangValidator -V --target-env vulkan1.2 -S comp \
    -P"#extension GL_GOOGLE_include_directive : enable" -I. \
    -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 -DDATA_A_Q4_K=1 \
    -DB_TYPE=float -DB_TYPEV2=vec2 -DB_TYPEV4=vec4 -DD_TYPE=float \
    mul_mat_vec_q4_k.comp -o mul_mat_vec_q4_k_f32_f32.spv
