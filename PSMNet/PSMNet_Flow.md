# PSMNet on the KV260: the complete data flow

This document follows one stereo frame through the live demo
(`application/demo_psmnet_live`). It goes from the cameras, through the three
models, to the pixels on the screen. Each stage lists what runs it (CPU, DPU
or the conv3d_fix PL kernel), the data type, the tensor shape, the size in
memory and the measured time.

Where the numbers come from:

- **Shapes, data types, fix points:** read from the compiled B512 xmodels
  (`model/README.md`).
- **Times:** from `DEEPHI_PROFILING=1 DEBUG_CONV3D_FPGA=1 ./demo_psmnet` on
  the board (Oct 15, 2026). `demo_psmnet` and `demo_psmnet_live` run the same
  `PsmNet` code, so the per-stage times are the same.
- **Sizes:** in MB = 10⁶ bytes.

**Reading int8 values.** The DPU and the conv3d kernel work on int8 numbers
with a fix point. An int8 value `q` at fix point `f` stands for the real
number `q / 2^f`. For example, `q = 40` at fix point 3 means 5.0. Each tensor
below carries its own fix point (`fix3`, `fix5`, ...).

---

## Contents

1. [Overview](#1-overview)
2. [Start-up: `main()`](#2-start-up-main)
3. [Cameras: GStreamer capture](#3-cameras-gstreamer-capture)
4. [Display pipeline](#4-display-pipeline)
5. [Threads](#5-threads)
6. [Creating the PsmNet object (loading the models)](#6-creating-the-psmnet-object-loading-the-models)
7. [One frame: `PsmNet::run()`](#7-one-frame-psmnetrun)
   - [7.1 Resize to the model input](#71-resize-to-the-model-input)
   - [7.2 Kernel 0: left feature extraction](#72-kernel-0-left-feature-extraction)
   - [7.3 Kernel 1: right feature extraction](#73-kernel-1-right-feature-extraction)
   - [7.4 Cost volume](#74-cost-volume)
   - [7.5 Kernel 2: 3D cost filtering](#75-kernel-2-3d-cost-filtering)
   - [7.6 LutSfm: softmax and disparity regression](#76-lutsfm-softmax-and-disparity-regression)
8. [Result image: `get_result()`](#8-result-image-get_result)
9. [Colour map and display](#9-colour-map-and-display)
10. [Shutdown](#10-shutdown)
11. [Summary tables](#11-summary-tables)

---

## 1. Overview

```
 camera L ──GStreamer──► BGR uint8 640×480 ─┐
 camera R ──GStreamer──► BGR uint8 640×480 ─┤
                                             ▼  inference thread
                          cv::resize → BGR uint8 960×576 (×2)
                                             │
   kernel 0 (left)  ─ DPU sg1 → CPU Resize ×4 → DPU sg6 ─► features L  int8 [144,240,32]
   kernel 1 (right) ─ DPU sg1 → CPU Resize ×4 → DPU sg6 ─► features R  int8 [144,240,32]
                                             │
                     CostVolume (CPU, NEON) ─► int8 [144,240,48,64]   106 MB
                                             │
   kernel 2 (GraphRunner): 28 conv3d on the PL kernel + 11 DPU subgraphs
                          ─► int8 [576,960,192] → fix2float → float32  425 MB
                                             │
                     LutSfm (CPU, 4 threads) ─► float disparity [576,960]
                                             │
             get_result ─► gray uint8 960×576 → colour map JET
                                             ▼  display thread
          canvas 1280×720 → GStreamer appsrc → RGB16 → /dev/fb0
```

There is **no float32 image data** before the very end. Camera frames are
8-bit BGR (`CV_8UC3`). The models work on int8. The first float32 tensor is
the output of kernel 2's last op (`fix2float`), followed by the float
disparity map from LutSfm.

---

## 2. Start-up: `main()`

`demo_psmnet_live.cpp`, `main()`:

1. Initialises glog and installs handlers for `SIGINT` / `SIGTERM`. Ctrl-C
   sets a global `g_stop` flag; every loop checks it.
2. Reads the environment variables, with these defaults:

   | variable | default |
   |---|---|
   | `IMG_W`, `IMG_H` | 640, 480 |
   | `CAM_FPS` | 30 |
   | `CAM_LEFT`, `CAM_RIGHT` | `/dev/video0`, `/dev/video2` |
   | `DISP_W`, `DISP_H` | 1280, 720 |
   | `DISP_FPS` | 5 |
   | `DEBUG` | 0 |
   | `DEBUG_DIR` | `data` |
   | `DEMO_VIDEO_WRITER` | the display pipeline (section 4) |

   The full table is in [application/README.md](application/README.md#environment-variables).
3. **`DEBUG=1`:** no cameras are opened. The demo lists `DEBUG_DIR/left/*` and
   pairs each file with `DEBUG_DIR/right/<same name>`.
4. **Otherwise:** it opens both cameras (section 3) and stops with an error if
   either fails.
5. Opens the display writer (section 4).
6. Starts the threads (section 5) and becomes the display loop itself.

---

## 3. Cameras: GStreamer capture

Each camera is a `Camera` object holding a `cv::VideoCapture` opened with
`cv::CAP_GSTREAMER` on this pipeline (here for the left camera):

```
v4l2src device=/dev/video0 do-timestamp=true
  ! image/jpeg,width=640,height=480,framerate=30/1
  ! jpegdec
  ! videoconvert ! video/x-raw,format=BGR
  ! appsink drop=true max-buffers=1 sync=false
```

| element | what it does | data out |
|---|---|---|
| `v4l2src` | reads the USB camera via Video4Linux2 | MJPEG frames from the camera |
| `image/jpeg,...` caps | asks the camera for MJPEG 640×480 at 30 fps (must be a mode both cameras support) | compressed JPEG, a few tens of KB per frame |
| `jpegdec` | decodes the JPEG on the CPU | raw YUV/RGB |
| `videoconvert` + `format=BGR` | converts to the byte order OpenCV uses | BGR, 3 bytes per pixel |
| `appsink drop=true max-buffers=1` | hands frames to OpenCV, keeps only the newest and drops older ones | — |

Each capture thread runs `Camera::loop()`. It calls `cap.read(frame)` as fast
as frames arrive and stores a copy in `latest`, protected by a mutex.

| data | type | shape | size |
|---|---|---|---|
| one camera frame | `cv::Mat`, `CV_8UC3` (uint8 BGR) | 480 rows × 640 columns × 3 | 0.92 MB |

The inference thread later takes a copy of the newest left and right frame.
Frames that arrive while an inference is running are overwritten: the demo
always works on the most recent pair.

In `DEBUG` mode the frames come from `cv::imread`. That is still `CV_8UC3`
BGR, at whatever size the files have.

---

## 4. Display pipeline

`main()` opens a `cv::VideoWriter` with `cv::CAP_GSTREAMER`, 5 fps and a
1280×720 colour canvas, on the pipeline in `DEMO_VIDEO_WRITER`:

```
appsrc
  ! queue max-size-buffers=2 leaky=downstream
  ! videoconvert n-threads=2 ! video/x-raw,format=RGB16
  ! fbdevsink device=/dev/fb0 sync=false
```

| element | what it does |
|---|---|
| `appsrc` | receives the BGR canvas written with `writer << canvas` |
| `queue ... leaky=downstream` | holds at most 2 frames and drops old ones if the screen falls behind |
| `videoconvert` → `RGB16` | converts 24-bit BGR to 16-bit RGB565, the frame-buffer format (1280×720×2 = 1.84 MB per frame) |
| `fbdevsink /dev/fb0` | writes the pixels straight into the Linux frame buffer (HDMI/DisplayPort output) |

---

## 5. Threads

| thread | function | work |
|---|---|---|
| capture L | `Camera::loop()` | reads the left camera continuously (not started in `DEBUG` mode) |
| capture R | `Camera::loop()` | reads the right camera continuously (not started in `DEBUG` mode) |
| inference | `inference_loop()` | creates `PsmNet`, then repeats: take the newest pair → `run()` → `get_result()` → colour map → publish |
| main (display) | `main()` loop | every 200 ms (5 fps) draws the canvas and writes it to the display pipeline |

The inference thread publishes its result in a `Shared` struct, protected by
a mutex: the input image, the coloured disparity, the frame count and the
run time. The display thread reads it.

---

## 6. Creating the PsmNet object (loading the models)

The inference thread first calls `vitis::ai::PsmNet::create()`. That builds
`PsmNetImp` (`application/psmnet.cpp`). This happens **once** and takes about
**4 s**. The constructor does the following.

### 6.1 Kernel 0 and kernel 1: `DpuTask`

```cpp
tasks_.emplace_back(vitis::ai::DpuTask::create("PSMNet_pruned_0_pt/PSMNet_pruned_0_pt.xmodel"));
tasks_.back()->setMeanScaleBGR({103.53, 116.28, 123.675}, {0.017429, 0.017507, 0.01712475});
```

The same is done for `PSMNet_pruned_1_pt`. A `DpuTask`:

- loads the xmodel;
- creates one DPU runner per **DPU** subgraph (2 per model);
- allocates the input and output buffers of those subgraphs in DDR memory
  the DPU can reach.

It does **not** run the CPU subgraphs of these models; the application does
that work itself (section 7.2).

The mean and scale are the ImageNet normalisation the model was trained
with:

- means 123.675 / 116.28 / 103.53 for R / G / B;
- scales ≈ 1/58.4, 1/57.1, 1/57.4.

### 6.2 Kernel 2: `GraphRunner`

```cpp
graph2_ = xir::Graph::deserialize("PSMNet_pruned_2_pt/PSMNet_pruned_2_pt.xmodel");
graph_runner2_ = vitis::ai::GraphRunner::create_graph_runner(graph2_.get(), attrs2_.get());
```

The GraphRunner runs the **whole** graph: DPU and CPU subgraphs. Kernel 2
has 24 subgraphs (section 7.5). For each one it creates:

- **11 DPU subgraphs:** a DPU runner.
- **12 CPU subgraphs:** a `cpu_task` runner. For every CPU op type it loads
  the op library `libvart_op_imp_<type>.so` from `/usr/lib`:
  - `libvart_op_imp_conv3d-fix.so` and `libvart_op_imp_transposed-conv3d-fix.so`:
    our conv3d libraries (`kernel/fpga`). They send each layer to the
    conv3d_fix PL kernel.
  - the Vitis AI built-in libraries for `const-fix` (weights and biases) and
    `fix2float`.

It also allocates every intermediate tensor of the graph, roughly 1.2 GB in
total (summed from the tensor list in section 7.5, including the runtime's copies). The largest are listed in [section 11](#11-summary-tables). Where a
tensor passes from one subgraph to the next, it is shared without a copy
(`ZERO_COPY = 1` in the log) whenever the runtime allows.

The app wraps the GraphRunner's input and output buffers as library tensors
(`to_tensor`), which records the shape, data type, fix point and data
pointers:

- **input:** `[1, 144, 240, 48, 64]` int8 fix3 (the cost volume);
- **output:** `[1, 576, 960, 192, 1]` float32 (the logits).

### 6.3 Wiring the CPU stages

1. **Find the tensors by name** (`sort_tensors`, matched by layer-name substring):
   - kernel 0/1 outputs of DPU subgraph 1: `layer2__BasicBlock_15__Add`,
     `layer4__BasicBlock_2__Add`, `branch4__`, `branch3__`, `branch2__`,
     `branch1__`;
   - the matching inputs of DPU subgraph 2: the two `layer...` tensors and
     `upsample4__` … `upsample1__`.
2. **8 `Resize` objects**, 4 per image: `branchN → upsampleN`
   (`application/resize.cpp`).
3. **1 `CostVolume` object**: left features + right features → kernel-2 input
   buffer (`application/cost_volume.cpp`).
4. **1 `LutSfm` object** on the kernel-2 output. It reads the logits' fix
   point from the model, which is **1** (the input of the tail `fix2float`),
   and builds a 256-entry exp table from it (`application/lut_sfm.cpp`).

### 6.4 First use of the PL kernel

The conv3d libraries open the XRT device and the conv3d_fix compute unit the
first time a layer runs:

- they read the xclbin path from `/etc/vart.conf`;
- the log shows `conv3d_fix: xclbin /lib/firmware/xilinx/dpu512_c/dpu.xclbin, cu_index 0`.

They also pack each layer's weights once, the first time that layer runs.

---

## 7. One frame: `PsmNet::run()`

The inference thread builds `imgs = {(left, right)}` (batch 1) and calls
`psmnet->run(imgs)`.

### 7.1 Resize to the model input

```cpp
cv::resize(imgs[i].first,  l, cv::Size(960, 576));   // bilinear
cv::resize(imgs[i].second, r, cv::Size(960, 576));
```

| | runs on | type | shape | size |
|---|---|---|---|---|
| in | CPU (OpenCV) | uint8 BGR | 480 × 640 × 3 | 0.92 MB each |
| out | | uint8 BGR | 576 × 960 × 3 | 1.66 MB each |

The 4:3 camera image is stretched to the model's 5:3 aspect ratio.

### 7.2 Kernel 0: left feature extraction

Model `PSMNet_pruned_0_pt` (233 ops, 8 subgraphs). This is the 2D CNN feature
extractor: a ResNet-style backbone and spatial pyramid pooling (4 average-pool
branches). It turns the 576×960 image into a 144×240 feature map with 32
channels, a quarter of the resolution.

| sg | device | contents | run by | input | output | time |
|---|---|---|---|---|---|---|
| 0 | USER | `data-fix` (input quantisation) | `setImageRGB` on the CPU | uint8 BGR 576×960×3 | int8 `[1,576,960,3]` fix5, 1.66 MB | (CPU, part of `run`) |
| 1 | **DPU** | backbone + 4 pyramid pooling branches: 59 conv2d, 25 eltwise, 4 avg-pool | DPU | int8 `[1,576,960,3]` fix5 | 6 tensors, below | **171 ms** |
| 2–5 | CPU | 4 × `upsample-fix` (bilinear to 144×240) | **not run by Vitis AI**; the app's NEON `Resize` does it | the 4 branch tensors | 4 × int8 `[1,144,240,32]` fix3, 1.11 MB each | 28 ms total (with the copies) |
| 6 | **DPU** | concat of all features + 2 conv2d (`lastconv`) | DPU | 6 tensors, 7.0 MB total | int8 `[1,144,240,32]` fix3, 1.11 MB | **108 ms** |
| 7 | CPU | `fix2float` | **not run**; the app takes the int8 output of sg 6 directly | — | (would be float32, 4.42 MB) | — |

**Step by step:**

1. **`setImageRGB(left)`: normalisation, CPU (Vitis AI library, NEON).**
   - For every pixel and channel *c* it computes
     `(pixel[c] − mean[c]) × scale[c] × 2^5` and truncates it to int8.
     2^5 is the input tensor's fix point 5.
   - It writes channel *c* to position 2 − *c*. The camera frame is BGR and
     the means are given in BGR order, so each colour gets its own
     mean/scale, and the result is in the RGB order the model was trained on.
   - Out: int8 `[1, 576, 960, 3]` fix5, 1.66 MB, written straight into the
     DPU's input buffer.

2. **`tasks_[0]->run(0u)`: DPU subgraph 1, 171 ms.**
   - The DPU (B512, 200 MHz with a 400 MHz DSP clock) runs the backbone and
     the pyramid branches.
   - Outputs (int8, all `[1, H, W, C]`):

     | tensor | shape | fix | size | used for |
     |---|---|---|---|---|
     | `layer2__BasicBlock_15__Add` | `[1,144,240,64]` | 3 | 2.21 MB | skip feature for the concat |
     | `layer4__BasicBlock_2__Add` | `[1,144,240,12]` | 3 | 0.41 MB | skip feature for the concat |
     | `branch1` (avg-pool 64) | `[1,2,3,32]` | 5 | 192 B | pyramid level 1 |
     | `branch2` (avg-pool 32) | `[1,4,7,32]` | 5 | 896 B | pyramid level 2 |
     | `branch3` (avg-pool 16) | `[1,9,15,32]` | 4 | 4.3 KB | pyramid level 3 |
     | `branch4` (avg-pool 8) | `[1,18,30,32]` | 4 | 17 KB | pyramid level 4 |

3. **4 × `Resize`: CPU, NEON, in the app.**
   - Each pyramid branch is upsampled bilinearly (half-pixel centres) to
     144×240. At the same time it is converted from its fix point (5 or 4) to
     the concat input's fix point 3: the values are multiplied by 0.25 or 0.5
     and rounded half up, as the DPU rounds.
   - Out: 4 × int8 `[1,144,240,32]` fix3, 1.11 MB each, written straight into
     DPU subgraph 6's input buffers.
   - This replaces the model's own CPU subgraphs 2–5.

4. **2 × `copy_into_tensor`: CPU, NEON.**
   - The two `layer…` tensors go from subgraph 1's output buffers to
     subgraph 6's input buffers.
   - Both sides are at fix point 3, so this is a plain `memcpy` (2.21 MB + 0.41 MB).

5. **`tasks_[0]->run(1u)`: DPU subgraph 6, 108 ms.**
   - Concatenates the 6 inputs (64 + 12 + 4 × 32 = 204 channels) and runs two
     conv2d layers.
   - Out: **left feature map**, int8 `[1, 144, 240, 32]` fix3, 1.11 MB.

### 7.3 Kernel 1: right feature extraction

Exactly the same as 7.2, on the right image, with the second `DpuTask` (model
`PSMNet_pruned_1_pt`; same layers, different tensor names). DPU times 171 ms +
108 ms. Out: **right feature map**, int8 `[1, 144, 240, 32]` fix3, 1.11 MB.

Kernels 0 and 1 together: **≈ 0.62 s**.

### 7.4 Cost volume

`cost_volume_->run()`, `application/cost_volume.cpp`, CPU with NEON, **≈ 62 ms**.

For every pixel (h, w) and every candidate disparity m = 0…47, the cost
volume stores the left feature at (h, w) next to the right feature at
(h, w − m), giving 32 + 32 = 64 channels. Where w − m is outside the image
(w < m), the entry is zero. 48 disparities at quarter resolution cover
192 pixels of disparity at full resolution.

| | type | shape | fix | size |
|---|---|---|---|---|
| in | int8 | 2 × `[1,144,240,32]` | 3 | 2 × 1.11 MB |
| out | int8 | `[1, 144, 240, 48, 64]` (H, W, D, C) | 3 | **106.17 MB** |

The features and the cost volume are both at fix point 3, so no
requantisation is needed: the inner loop is just `memcpy` / `memset`.

The output is written straight into the GraphRunner's input buffer, so there
is no extra copy (`ZERO_COPY = 1 ... From : USER ... To : CPU subgraph_..._dres0...`).

### 7.5 Kernel 2: 3D cost filtering

Model `PSMNet_pruned_2_pt` (138 ops, 24 subgraphs). The app:

1. calls `sync_for_write` on the input (cache flush, so the hardware sees
   the 106 MB written by the CPU);
2. calls `execute_async` + `wait`;
3. calls `sync_for_read` on the output.

The GraphRunner then runs the 24 subgraphs in order.

All tensors are 5-D int8 `[N, H, W, D, C]`. Three resolutions occur:

| level | H × W × D | size with 26 channels | with 32 channels |
|---|---|---|---|
| full | 144 × 240 × 48 | 43.13 MB | — |
| ½ | 72 × 120 × 24 | — | 6.64 MB |
| ¼ | 36 × 60 × 12 | (internal to the CPU subgraphs) | |

**How each kind of subgraph runs:**

- **CPU subgraphs (conv3d).** `cpu_task` calls our op library for each
  `conv3d-fix` / `transposed-conv3d-fix` op. The library sends the layer to
  the **conv3d_fix PL kernel**:
  1. copy the input into an XRT buffer;
  2. start the kernel;
  3. copy the output back.

  All 28 layers log `: FPGA`. The `const-fix` ops just hand over the weights
  and biases (tens of µs).
- **DPU subgraphs.** These are the residual additions (`eltwise-fix`) and,
  at the end, the upsampling. `upload` / `download` ops move data between
  DDR and the DPU.
- **Between subgraphs.** Where one DPU output feeds several DPU subgraphs,
  the runtime copies it (`COPY_TENSOR_BUFFER`, 26 ms for a 43 MB tensor,
  4 ms for a 6.6 MB one). Before and after CPU subgraphs it syncs the caches
  (`CPU_SYNC_FOR_READ` / `_WRITE`, 0.1–7 ms).

| sg | device | contents | in (int8) | out (int8 unless noted) | time |
|---|---|---|---|---|---|
| 0 | USER | input (cost volume) | — | `[1,144,240,48,64]` fix3, 106.17 MB | — |
| 1 | CPU → **PL** | **dres0** (2 conv3d) + **dres1** (2 conv3d): first filtering, 64 → 26 channels, full resolution | 106.17 MB | 2 × `[1,144,240,48,26]` fix4, 43.13 MB each | **1 721 ms** (805 + 396 + 287 + 233) |
| 2 | DPU | `Add_add1`: dres0 + dres1 (residual) | 2 × 43.13 MB | `[1,144,240,48,26]` fix3, 43.13 MB | 39 ms, then 3 × 26 ms copies |
| 3 | CPU → **PL** | **hourglass 1 (dres2)**, first half: conv1 (stride 2, 26 → 20), conv2 (20 → 32), conv3 (stride 2, 32 → 6), conv4 (6 → 6), conv5 (transposed, up to ½) | 43.13 MB | 2 × `[1,72,120,24,32]` fix4, 6.64 MB each | 190 ms |
| 4 | DPU | add (skip connection inside hourglass 1) | 2 × 6.64 MB | `[1,72,120,24,32]` fix2, 6.64 MB | 8 ms |
| 5 | CPU → **PL** | dres2 conv6 (transposed, ½ → full, 32 → 26) | 6.64 MB | `[1,144,240,48,26]` fix3, 43.13 MB | 136 ms |
| 6 | DPU | `Add_add2`: hourglass 1 output + add1 | 2 × 43.13 MB | `[1,144,240,48,26]` fix3, 43.13 MB | 39 ms |
| 7 | CPU → **PL** | **hourglass 2 (dres3)**: conv1 (stride 2, 26 → 6), conv2 (6 → 32) | 43.13 MB | `[1,72,120,24,32]` fix4, 6.64 MB | 131 ms |
| 8 | DPU | add (skip from hourglass 1) | 2 × 6.64 MB | `[1,72,120,24,32]` fix2, 6.64 MB | 8 ms |
| 9 | CPU → **PL** | dres3 conv3 (stride 2), conv4, conv5 (transposed, up to ½) | 6.64 MB | `[1,72,120,24,32]` fix4, 6.64 MB | 42 ms |
| 10 | DPU | add (skip from hourglass 1) | 2 × 6.64 MB | `[1,72,120,24,32]` fix3, 6.64 MB | 8 ms |
| 11 | CPU → **PL** | dres3 conv6 (transposed, ½ → full) | 6.64 MB | `[1,144,240,48,26]` fix3, 43.13 MB | 136 ms |
| 12 | DPU | `Add_add3`: hourglass 2 output + add1 | 2 × 43.13 MB | `[1,144,240,48,26]` fix3, 43.13 MB | 39 ms |
| 13 | CPU → **PL** | **hourglass 3 (dres4)**: conv1 (stride 2), conv2 | 43.13 MB | `[1,72,120,24,32]` fix4, 6.64 MB | 132 ms |
| 14 | DPU | add (skip from hourglass 2) | 2 × 6.64 MB | `[1,72,120,24,32]` fix3, 6.64 MB | 8 ms |
| 15 | CPU → **PL** | dres4 conv3 (stride 2), conv4, conv5 (transposed) | 6.64 MB | `[1,72,120,24,32]` fix4, 6.64 MB | 42 ms |
| 16 | DPU | add (skip from hourglass 1) | 2 × 6.64 MB | `[1,72,120,24,32]` fix3, 6.64 MB | 8 ms |
| 17 | CPU → **PL** | dres4 conv6 (transposed, ½ → full) | 6.64 MB | `[1,144,240,48,26]` fix3, 43.13 MB | 136 ms |
| 18 | DPU | `Add_add4`: hourglass 3 output + add1 | 2 × 43.13 MB | `[1,144,240,48,26]` fix3, 43.13 MB | 39 ms |
| 19 | CPU → **PL** | **classif3**: 2 conv3d (26 → 4, ReLU; 4 → 1) on the add4 output | 43.13 MB | `[1,144,240,48,1]` fix2, 1.66 MB | 436 ms |
| 20 | CPU → **PL** | **classif2**: same, on the add3 output | 43.13 MB | `[1,144,240,48,1]` fix2, 1.66 MB | 437 ms |
| 21 | CPU → **PL** | **classif1**: same, on the add2 output | 43.13 MB | `[1,144,240,48,1]` fix2, 1.66 MB | 436 ms |
| 22 | DPU | `Add_add5`: sums the 3 classifier outputs and upsamples 4× in H, W and D (trilinear) to 576 × 960 × 192. The DPU does this with reshape, pad and 2 transposed conv2d ops. | 3 × 1.66 MB | `[1,576,960,192,1]` fix1, **106.17 MB** | **880 ms** |
| 23 | CPU | `fix2float` (Vitis AI built-in) | 106.17 MB int8 | **float32** `[1,576,960,192,1]`, **424.67 MB** | 120 ms (+ 7 ms sync) |

**Notes on kernel 2:**

- **Count:** 28 conv3d layers in total (22 `conv3d-fix` + 6
  `transposed-conv3d-fix`), in 9 CPU subgraphs. All run on the PL kernel,
  together **≈ 3.97 s**.
- **Hourglass:** each hourglass shrinks the volume twice (stride-2
  convolutions to ½ and ¼ resolution) for wider context, then grows it back
  with two transposed convolutions. The DPU adds the skip connections.
- **Output heads:** the three classifiers turn each hourglass output into one
  matching score per (h, w, d). Their outputs are added up on the DPU.
- **Final scores:** after the 4× upsampling, every pixel of the 576×960 image
  has a score for each of 192 disparities. The scores are int8 at fix point 1,
  so a step is 0.5, and `fix2float` turns them into float32 (value = q / 2).
- **Total for kernel 2:** ≈ **5.33 s**.

### 7.6 LutSfm: softmax and disparity regression

`lut_sfm_->run()`, `application/lut_sfm.cpp`, CPU, 4 threads (one per
Cortex-A53 core, `PSMNET_SFM_THREADS`), **≈ 0.7 s**.

For each of the 576 × 960 = 552,960 pixels:

1. Read the 192 float scores and turn them back into the integers they came
   from (score × 2, because the fix point is 1).
2. Softmax over the 192 disparities.
   - The score differences are whole numbers between 0 and 255, so every
     `exp()` comes from a 256-entry lookup table.
   - That gives the same result as the float softmax, without calling
     `exp()`.
3. Disparity = Σ d × probability(d). This is the expected disparity, a float
   with sub-pixel precision.

| | type | shape | size |
|---|---|---|---|
| in | float32 | `[576, 960, 192]` | 424.67 MB |
| out | float32 | `[576, 960]` | 2.21 MB |

Rows are split evenly across the 4 threads.

---

## 8. Result image: `get_result()`

`PsmNetImp::get_result()`, CPU, a few ms.

For every pixel: `gray = (int)disparity × 1.7`, stored in all three channels.

| | type | shape | size |
|---|---|---|---|
| in | float32 disparity | 576 × 960 | 2.21 MB |
| out | `cv::Mat CV_8UC3` (gray in B, G and R) | 576 × 960 × 3 | 1.66 MB |

The factor 1.7 spreads disparities of 0–150 pixels over 0–255. Disparities
above 150 do not fit in 8 bits and are not clamped (`TODO: verify` how they
look on screen; a `cv::saturate_cast` would clamp them).

`demo_psmnet` (single-image demo) writes this image to `result_psmnet_0.jpg`.

---

## 9. Colour map and display

Back in `inference_loop()`:

1. `cv::cvtColor(result[0], gray, COLOR_BGR2GRAY)`: 576 × 960, 1 channel,
   0.55 MB.
2. `cv::applyColorMap(gray, color, COLORMAP_JET)`: 576 × 960 × 3, 1.66 MB.
   Near objects (large disparity) turn red, far ones blue.
3. Under the `Shared` mutex: store the left input, the colour map, the run
   time and the frame number, then log `result #n <name> in X s`.
4. Take the next newest camera pair and start again (section 7).

The display thread (`main()`) runs every 200 ms (`DISP_FPS` = 5),
independently of the inference:

1. Clear a 1280 × 720 `CV_8UC3` canvas (2.76 MB).
2. Draw four 640 × 360 quadrants. `draw_fit` scales each image to fit,
   keeping its aspect ratio (nearest-neighbour), and adds a label.

   | quadrant | image | label |
   |---|---|---|
   | top left | live left frame (newest) | `LIVE L` |
   | top right | live right frame (newest) | `LIVE R` |
   | bottom left | the left frame of the last finished inference | `INPUT #n` |
   | bottom right | its disparity colour map | `DISPARITY x.x s (running y s)`: last run time and how long the current run has taken so far |

3. `writer << canvas`: the canvas goes through the display pipeline
   (section 4). It is converted to RGB565 and written to `/dev/fb0`.

The live views therefore stay smooth at 5 fps, while the disparity updates
once per inference.

---

## 10. Shutdown

1. Ctrl-C sets `g_stop`.
2. The capture threads and the display loop end; the inference thread
   finishes its current run.
3. `main()` joins all threads and releases the writer.
4. When the inference thread leaves `inference_loop()`, the `PsmNet` object is
   destroyed:
   - the DPU runners, the GraphRunner and all its buffers (≈ 1.2 GB) are
     freed;
   - the conv3d library releases its XRT buffers.

---

## 11. Summary tables

### Where each stage runs

| stage | CPU | DPU | conv3d_fix PL kernel |
|---|---|---|---|
| Camera capture, JPEG decode, BGR conversion | ✓ (GStreamer) | | |
| Resize to 960 × 576 | ✓ (OpenCV) | | |
| Input normalisation (`setImageRGB`) | ✓ (Vitis AI, NEON) | | |
| Kernels 0/1: backbone + pyramid pooling, concat + lastconv (2 DPU subgraphs each) | | ✓ | |
| Kernels 0/1: pyramid upsampling (`Resize` × 4) and skip-feature copies | ✓ (app, NEON) | | |
| Cost volume | ✓ (app, NEON) | | |
| Kernel 2: 28 conv3d layers (9 CPU subgraphs) | (op library: planning, copies) | | ✓ |
| Kernel 2: residual adds (10 DPU subgraphs) | | ✓ | |
| Kernel 2: sum of heads + 4× trilinear upsampling (1 DPU subgraph) | | ✓ | |
| Kernel 2: `fix2float` (1 CPU subgraph) | ✓ (Vitis AI) | | |
| Softmax + disparity regression (LutSfm) | ✓ (app, 4 threads) | | |
| Result image, colour map, display canvas | ✓ (OpenCV) | | |
| Display output | ✓ (GStreamer → frame buffer) | | |

### Data type and size along the way

| point in the flow | type | shape | size |
|---|---|---|---|
| camera frame | uint8 BGR | 480 × 640 × 3 | 0.92 MB |
| model input image | uint8 BGR | 576 × 960 × 3 | 1.66 MB |
| normalised DPU input | int8 fix5 | `[1,576,960,3]` | 1.66 MB |
| feature map (per image) | int8 fix3 | `[1,144,240,32]` | 1.11 MB |
| cost volume | int8 fix3 | `[1,144,240,48,64]` | 106.17 MB |
| full-resolution 3D features | int8 fix3/fix4 | `[1,144,240,48,26]` | 43.13 MB each |
| half-resolution 3D features | int8 fix2–4 | `[1,72,120,24,32]` | 6.64 MB each |
| classifier outputs | int8 fix2 | `[1,144,240,48,1]` | 1.66 MB each |
| upsampled scores | int8 fix1 | `[1,576,960,192,1]` | 106.17 MB |
| scores after `fix2float` | **float32** | `[1,576,960,192,1]` | **424.67 MB** |
| disparity | **float32** | 576 × 960 | 2.21 MB |
| result image | uint8 (gray in 3 channels) | 576 × 960 × 3 | 1.66 MB |
| colour map | uint8 BGR | 576 × 960 × 3 | 1.66 MB |
| display canvas | uint8 BGR → RGB565 | 720 × 1280 × 3 → 720 × 1280 × 2 | 2.76 MB → 1.84 MB |

### Time per frame (steady state)

| stage | time |
|---|---|
| Resize + normalisation + kernels 0/1 (DPU 2 × 279 ms, Resize 2 × 28 ms) | 0.62 s |
| Cost volume | 0.06 s |
| Kernel 2: 28 conv3d layers on the PL kernel | 3.97 s |
| Kernel 2: DPU adds (10 subgraphs) | 0.20 s |
| Kernel 2: head sum + 4× upsampling (DPU) | 0.88 s |
| Kernel 2: `fix2float` + syncs + copies | 0.28 s |
| LutSfm | ~0.7 s |
| `get_result` + colour map | a few ms |
| **Total** | **≈ 6.7 s** |

One-time cost at start-up: ≈ 4 s to load the models and allocate the buffers.
To reproduce the timings, run the profile command in
[application/README.md](application/README.md#demo_psmnet)
(`DEEPHI_PROFILING=1`, optionally with `DEBUG_CONV3D_FPGA=1`).
