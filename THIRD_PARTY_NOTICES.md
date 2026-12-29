# Third-party notices

The project license covers original Moenet code. The build integrates pinned llama.cpp and GGML sources. Some patch files contain excerpts for applying and validating these changes. The applicable upstream notice follows.

## llama.cpp and GGML

[Upstream source at b13735](https://github.com/ggml-org/llama.cpp/tree/b13735)

MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Prebuilt runtime packages

The Windows and Linux downloads contain modified llama.cpp and GGML binaries built for this trial, the [Node.js v22.23.2 distribution](https://nodejs.org/dist/v22.23.2/) and a copy of each upstream notice. The Windows download uses the GGML Vulkan backend from [llama.cpp b13735](https://github.com/ggml-org/llama.cpp/releases/tag/b13735) and includes the [MSYS2 UCRT64 OpenSSL package](https://repo.msys2.org/mingw/ucrt64/), version 4.1.1-3. The Linux server uses the host OpenSSL CLI to issue certificates.

See `notices/LICENSE-llama.cpp`, `notices/LICENSE-jsonhpp`, `notices/LICENSE-shaderc` and `notices/LICENSE-node` inside the binary archives. Windows additionally includes `notices/LICENSE-openssl`. Node's notices cover its bundled dependencies. GPU drivers and system runtime libraries are provided by the host.

The native GPU libraries are Moenet code. `libmoenet_hip.so` was compiled with AMD's HIP headers, whose MIT license is in `notices/LICENSE-hip`. It loads the ROCm runtime that the host provides. `moenet_cuda.dll` contains NVIDIA's static CUDA runtime, `cudart_static.lib`, which [Attachment A of the CUDA Toolkit license](https://docs.nvidia.com/cuda/eula/index.html) permits to be distributed with applications. This software contains components of the NVIDIA CUDA Toolkit, which remain subject to that license.

## Models and runtimes

Neither source nor prebuilt distributions include weights, shards or GPU drivers. Model artifacts and separately downloaded packages retain their own terms. Consult the [model's license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) and the [artifact notes](https://github.com/dsamford/moenet/blob/v0.1.0-alpha.10/docs/00-nano.md) before obtaining or transferring model files.
