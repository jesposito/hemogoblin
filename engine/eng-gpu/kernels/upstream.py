"""Rebuild the driver module using an exact llama.cpp tree. Run via make upstream."""
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

REV = "050ee92d04c2e1f639025786dea701c70e7d4204"
SINGLE = "6db905fd7330a1684474c418282effaf8f418a6a"


def callable_kernel(text, name):
    # Only the declaration changes. The launch geometry moves to the C entry.
    start = 'static __global__ void ' + name + '('
    if text.count(start) != 1:
        raise ValueError(name)
    return text.replace(start, 'static __device__ __forceinline__ void ' + name + '(')


def extract(src):
    # quantize.cuh includes mmq.cuh. Stage both in the same header tree.
    p = src / 'mmq.cuh'
    text = p.read_text()
    template = 'template <ggml_type type, int mmq_x, bool need_check>'
    begin = text.index(template, text.index('// The mul_mat_q kernel implements'))
    end = text.index('struct mmq_args {', begin)
    text = text[:begin] + template + '\n' + text[text.index('static __global__ void mul_mat_q(', begin):end]
    # Keep the pinned reduction body too. Both kernels take their launch
    # bounds from our C entry points, including the half-height fixup.
    end = text.index('static __global__ void mul_mat_q_stream_k_fixup(')
    begin = text.rindex('__launch_bounds__', 0, end)
    text = text[:begin] + text[end:]
    text = callable_kernel(text, 'mul_mat_q_stream_k_fixup')
    p.write_text(callable_kernel(text, 'mul_mat_q'))

    p = src / 'mmvq.cu'
    text = p.read_text()
    begin = text.index('__launch_bounds__(calc_nwarps')
    end = text.index('\n}', text.index('static __global__ void mul_mat_vec_q(')) + 2
    text = text[:begin] + text[text.index('static __global__ void mul_mat_vec_q('):end]
    p.write_text(callable_kernel(text, 'mul_mat_vec_q'))

    p = src / 'quantize.cu'
    text = p.read_text()
    text = (text[:text.index('__launch_bounds__')] +
            text[text.index('static __global__ void quantize_q8_1('):text.index('__device__ __forceinline__ uint8_t compute_e8m0_scale')] +
            text[text.index('template <mmq_q8_1_ds_layout ds_layout>'):text.index('void quantize_row_q8_1_cuda(')])
    p.write_text(callable_kernel(callable_kernel(text, 'quantize_q8_1'), 'quantize_mmq_q8_1'))


def extract_single(src):
    # b13707 packs a vector in the same layout, so only its row kernel is staged.
    p = src / 'mmvq.cu'
    text = p.read_text()
    begin = text.index('__launch_bounds__(calc_nwarps')
    start = text.index('static __global__ void mul_mat_vec_q(')
    text = text[:begin] + text[start:text.index('\n}', start) + 2]
    p.write_text(callable_kernel(text, 'mul_mat_vec_q'))


def extract_few(src):
    # The integer kernel for NVIDIA only. The RDNA kernel and the host code follow it.
    p = src / 'mmq-few.cu'
    text = p.read_text()
    text = text[:text.index('// RDNA version with WMMA')] + '#endif\n'
    bounds = '__launch_bounds__(MMQ_FEW_NWARPS*ggml_cuda_get_physical_warp_size(), 1)\nstatic __global__ void mul_mat_q_few('
    if text.count(bounds) != 1:
        raise ValueError('mul_mat_q_few')
    text = text.replace(bounds, bounds[bounds.index('static'):])
    p.write_text(callable_kernel(text, 'mul_mat_q_few'))

    text = (src / 'quantize.cu').read_text()
    load = text.index('template <typename src_t>\nstatic __device__ __forceinline__ float4 quantize_load4(')
    store = text.index('template <mmq_q8_1_ds_layout ds_layout, bool wmma>\nstatic __device__ __forceinline__ void quantize_mmq_few_store(')
    pack = text.index('static __global__ void quantize_mmq_few_q8_1(', store)
    code = text.index('struct alignas(4) mmq_i8x4')
    text = text[code:text.index('\n', code) + 1] + text[load:text.index('#if defined(BLACKWELL_MMA_AVAILABLE)', load)] + text[store:text.index('\n}', pack) + 3]
    (src / 'few-pack.cuh').write_text(callable_kernel(text, 'quantize_mmq_few_q8_1'))


def corrected_packer(repo, cuda):
    rev = '4066b9d406ec1dd4f82809cd735f515adca607ce'

    def read(path):
        return sp.check_output(['git', '-C', repo, 'show', rev + ':' + path])

    if read('LICENSE') != Path('kernels/LICENSE-ggml').read_bytes():
        raise ValueError('Review routed license and NOTICE')
    source = read('ggml/src/ggml-cuda/quantize.cu').decode()
    begin = source.index('template <typename src_t, mmq_q8_1_ds_layout ds_layout, bool scatter>')
    end = source.index('\n}', begin) + 2
    (cuda/'corrected.cuh').write_text(callable_kernel(source[begin:end], 'quantize_mmq_q8_1'))


def build(repo, tmp, name):
    rev = SINGLE if name in ('single', 'few') else REV
    archive = tmp / 'input.tar'
    sp.run(['git', '-C', repo, 'archive', '-o', archive, rev, 'LICENSE', 'ggml/include',
            'ggml/src/ggml-cuda', 'ggml/src/ggml-common.h', 'ggml/src/ggml-impl.h',
            'ggml/src/ggml-backend-impl.h'], check=True)
    sp.run(['tar', '-xf', archive, '-C', tmp], check=True)
    if (tmp/'LICENSE').read_bytes() != Path('kernels/LICENSE-ggml').read_bytes():
        raise ValueError('Review upstream license and NOTICE')
    src = tmp / 'ggml/src'
    cuda = src / 'ggml-cuda'
    if name == 'single':
        extract_single(cuda)
    elif name == 'few':
        extract_few(cuda)
    else:
        extract(cuda)
    if name == 'routed':
        corrected_packer(repo, cuda)
    elif name not in ('upstream', 'expert_mv', 'single', 'few'):
        raise ValueError(name)
    ptx = tmp / 'upstream.ptx'
    sp.run([os.environ['NVCC'], '--ptx', '-arch=compute_80', '-std=c++17',
            '-I', tmp/'ggml/include', '-I', src, '-I', cuda, f'kernels/{name}.cu', '-o', ptx], check=True)
    sp.run([os.environ['PTXAS'], '-arch=sm_86', ptx, '-o', tmp/'upstream.cubin'], check=True)
    text = ptx.read_text()
    if '.extern .func' in text:
        raise ValueError('PTX depends on an external function')
    out = Path(f'driver/{name}_ptx.wip')
    out.write_text('/// llama.cpp ' + rev + f' and kernels/{name}.cu. See NOTICE. Refresh with make {name}.\n'
                   'namespace eng_gpu\npriv fn ' + name + '_ptx() -> std.ffi.CStr { std.ffi.cstr_static("""\n' +
                   text.replace('$', '$$') + '\n""") }\n')
    out.replace(out.with_suffix('.blood'))


if __name__ == '__main__':
    with TemporaryDirectory() as root:
        build(sys.argv[1], Path(root), sys.argv[2] if len(sys.argv) > 2 else 'upstream')
