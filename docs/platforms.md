# Platforms

Linux x86-64 with AVX2 and one NVIDIA Blackwell card (sm_120); GCC 13+, CMake 3.24+, CUDA 13 and Python 3.10+.

What it is developed and measured on, called the **reference machine** in these pages: an RTX 5070 Ti Laptop with 12 GB, a Core Ultra 9
275HX, 30 GB of RAM and an NVMe SSD without DRAM. Settings and defaults are chosen there. A larger card or more RAM works and holds
more experts, but is not tested here.

The SSD matters for the two models that do not fit in RAM: they read gigabytes for each reply. Keep the packs on the fastest
drive.

An NVIDIA driver of the R580 branch or newer is needed (CUDA 13.0's Linux minimum is 580.95.05). Driver 615 builds before
615.71.09 make every reply loop endlessly: if output loops or looks garbled, update the driver before anything else.

## Container image

`Dockerfile` builds the engine, the server and the server's venv into one image on a CUDA 13 base. Building it needs no GPU.

```sh
docker build -t basalt .
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models" -p 8080:8080 basalt
```

- `/data` holds `basalt_config.json` and takes each model's log and parked conversations. The packs go on `/models`, and the config names
  them there (`/models/<pack>.basalt`).
- The entrypoint is `basalt serve --config /data/basalt_config.json --host 0.0.0.0`, which starts [the older
  engine](building.md#the-older-engine). For this one, give each model entry `"engine-bin": "/opt/basalt/bin/basalt-next"`.
- Arguments after the image name follow the entrypoint. Give `--api-key` when others can reach the port.
- The served port is `server.port` (8080), and the mapped port has to match it.

Benchmark and quality numbers describe native runs, not the container.

## FFmpeg for video

Video input loads FFmpeg's shared libraries at run time (libavformat, libavcodec, libavutil and libswscale of release 6, 7, 8 or 9; nothing
is linked or shipped). They are the distribution's runtime packages (`libavformat62` and its siblings on Ubuntu 26.04, `libavformat60`
on 24.04), found by the system loader. Without them video is off and the server says why.
GPU decoding needs an FFmpeg build with NVDEC (the distribution packages have it); without it
frames decode on the CPU.
