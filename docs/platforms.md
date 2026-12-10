# Platforms

Linux x86-64 with AVX2 (AVX-512 used when present) and an NVIDIA Blackwell card (sm_120); GCC 13+, CMake 3.24+, CUDA 13 and
Python 3.10+. CI builds it and runs the CPU tests; the GPU tests and the quality suite need a card.

The main card is always sm_120, with one exception in the multi-GPU tier: when built with `-DPEER_ADA=ON`, a second card of sm_89
(Ada) can be a Flash-Next peer that holds and computes experts (`gpu-mode peer`, [GPUs](configuration/gpus.md#an-older-peer-card));
every other path is Blackwell-only.

An NVIDIA driver of the R580 branch or newer is needed (CUDA 13.0's Linux minimum is 580.95.05). Driver 615 builds before
615.71.09 make every reply loop endlessly: if output loops or looks garbled, update the driver before anything else.

## Container image

`Dockerfile` builds the engine, the server and the server's venv into one image on a CUDA 13 base. Building it needs no GPU.

```sh
docker build -t basalt .
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models" -p 8080:8080 basalt
```

`/data` holds `basalt_config.json` (v2) and takes the server's
folder per model under `~/.cache/basalt`, where `HOME` points: its engine log and, when the conversation disk tier is on, that
tier. A pack is read where it lies, so the packs go on `/models` and the config names them by their mount path
(`/models/<pack>.basalt`); paths in the config are relative to the config file. The entrypoint is
`basalt serve --config /data/basalt_config.json --host 0.0.0.0` and arguments after the image name follow it (`--api-key KEY`).
The served port is `server.port` (8080) and the mapped host port has to match it; `--gpu` names the cards the container sees.

Benchmark and quality numbers describe native runs, not the container.

## Platform code

OS code lives only behind the platform layer: [platform code](architecture/platform-code.md).

## FFmpeg for video

Video input loads FFmpeg's shared libraries at run time (libavformat, libavcodec, libavutil and libswscale of release 6, 7, 8 or 9; nothing
is linked or shipped). They are the distribution's runtime packages (`libavformat62` and its siblings on Ubuntu 26.04, `libavformat60`
on 24.04), found by the system loader. Without them video is off and the server says why.
GPU decoding needs an FFmpeg build with NVDEC (the distribution packages have it); without it
frames decode on the CPU.
