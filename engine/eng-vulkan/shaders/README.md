# Vendored shaders

`mul_mat_vec_q4_k.comp`, `mul_mat_vec_base.glsl`, `mul_mat_vec_iface.glsl` and `types.glsl` are
copied unmodified from llama.cpp, commit `050ee92d0`, directory
`ggml/src/ggml-vulkan/vulkan-shaders`. They are MIT licensed; the notice is in `LICENSE` here and
must stay with them.

`mul_mat_vec_q4_k_f32_f32.spv` is the compiled form, checked in so that building and testing the
package needs no shader compiler. `build.sh` regenerates it.
