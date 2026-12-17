# TrafficIntersect-EdgeAI

**部署于 Arduino VENTUNO Q (Qualcomm NPU) 边缘设备的城市交叉口交通冲突实时预警系统**

**语言:** [Tiếng Việt](README.md) | [English](README.en.md) | **简体中文**

![Platform](https://img.shields.io/badge/Platform-Arduino_VENTUNO_Q_(Qualcomm_NPU)-00979D?style=flat-square)
![Python](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?style=flat-square)
![Detector](https://img.shields.io/badge/Detector-YOLO26n_(W8A16)-FF6F00?style=flat-square)
![Conflict Model](https://img.shields.io/badge/Conflict-ConflictNet-6A1B9A?style=flat-square)
![Level](https://img.shields.io/badge/Capstone-Level_3_%C2%B7_%E8%87%AA%E7%A0%94%E6%A8%A1%E5%9E%8B-0F766E?style=flat-square)
![Dataset](https://img.shields.io/badge/Dataset-FLUID-2E7D32?style=flat-square)
![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)

---

## 目录

- [概述与实施等级](#概述与实施等级)
- [演示幻灯片与视频展示](#演示幻灯片与视频展示)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
  - [1. 在 PC 上试运行 (ONNX CPU)](#1-在-pc-上试运行-onnx-cpu)
  - [2. 部署到 Arduino VENTUNO Q (NPU)](#2-部署到-arduino-ventuno-q-npu)
  - [3. 通过 Qualcomm Device Cloud 部署](#3-通过-qualcomm-device-cloud-部署)
  - [4. 命令行快速评估 (CLI)](#4-命令行快速评估-cli)
- [实验结果](#实验结果)
- [参考来源与团队自研部分](#参考来源与团队自研部分)
- [目录结构](#目录结构)
- [License](#license)
- [Citation](#citation)

---

## 概述与实施等级

- **选定实施等级：** **第 3 级 · 自定课题、自研模型**（针对高空俯视 8 类目标微调 `YOLO26n` 检测器，自主设计与训练时序冲突预测网络 `ConflictNet`，并独立开发完整推理流水线、常驻 C-QNN NPU Worker 与可视化监控界面）。
- **核心痛点：** 简单的车辆计数或二维像素距离阈值在车辆等红灯排队、相邻车道并行时极易产生大量误报。**TrafficIntersect-EdgeAI** 通过高空俯视 8 类目标检测、单应性矩阵（Homography）将轨迹投影至真实路面平面坐标（米），并利用轻量级深度学习网络 **ConflictNet** 直接在边缘端依据时序运动特征预测碰撞风险。

![TrafficIntersect-EdgeAI 监控界面演示](demo/demo_preview.gif)

---

## 演示幻灯片与视频展示

- **答辩幻灯片 (11 页):** [slides/TrafficIntersect_EdgeAI.pptx](slides/TrafficIntersect_EdgeAI.pptx) | [slides/slides.pdf](slides/slides.pdf) | 演讲稿与 Q&A: [slides/talk_script.md](slides/talk_script.md)
- **本地完整演示视频 (2 分 45 秒，涵盖 3 个路口):** [demo/demo_3intersections.mp4](demo/demo_3intersections.mp4)
- **3 路口连续合并演示视频 (FIDRT → FI → TI，冲突与真值匹配):** https://drive.google.com/open?id=1PSFzy_sTv3VH36E2ZbUwRTODNX6zd-5m
- **45 秒片段 — FIDRT (`20250120_video`, 真值匹配冲突 `score=0.71` & `0.63`):** https://drive.google.com/open?id=1cQeGA2O2fsJGA3f1_kMJOWxlHblDSgDI
- **45 秒片段 — FI (`20250121_video-2`, 真值匹配冲突 `score=0.68`):** https://drive.google.com/open?id=1LsbyGpx8L6FJ9YOvpfe4IS24dCR04DCu
- **45 秒片段 — TI (`20250529_video-2`, 真值匹配冲突 `score=0.69`):** https://drive.google.com/open?id=1kkc2sPEN1wpmMm33tLW9Gwjg8JJa7d9t
- **Operations 2 分 44 秒演示 (NPU 连续运行含冲突、8 色框与 km/h 车速):** https://drive.google.com/open?id=1lc_qwfi5udNvDAy49DFOkAzjGvJmU2lh
- **Operations 演示 (NPU 连续运行、8 色检测框与 km/h 车速):** https://drive.google.com/open?id=1sGQyVkSLvuQX591MQNgGAtj9L0-ljBuf
- **Traffic Engineering 完整界面功能演示 (含字幕说明):** https://drive.google.com/open?id=1tbD4BJ91elowXN80J3YvL6j7R7dEliHX
- **Google Drive 汇总文件夹:** https://drive.google.com/open?id=1Z1XxoiqrS5Dgmjs9UTZfr1TDvjxDXLaF

Web 监控平台（`FastAPI` + `WebSocket`）支持逐帧观察、指标核验与实时调试：

- **实时处理流：** 支持选择 `data/` 目录内置视频、本地上传任意 MP4 文件或直接调用浏览器摄像头，实时查看检测框、运动方向矢量及预测碰撞点。
- **`1.75x` 上下文裁剪告警 (Realtime Conflict Alerts)：** 检测到潜在碰撞车对时，系统自动裁剪 `1.75x` 放大区域保留周围路况上下文，对同车对重复告警进行去重，并将最新事件置顶显示。
- **可视化核验工具：** 一键开关红色冲突区域高亮（`🟥 Zone: ON/OFF`），暂停画面叠加真值标注并计算单帧 IoU（`👁 Show GT`），在几何规则（**TTC + DGT**）与 **ConflictNet** 间即时切换，并通过 **Pipeline Latency** 查看各阶段耗时。

---

## 系统架构

```mermaid
flowchart LR
    A["4K 视频帧<br/>(缩放至 384×640)"] --> B["1. YOLO26n W8A16<br/>(NPU / c_worker)"]
    B --> C["2. NMS 与单应性变换 H<br/>(CPU → 地面米制坐标)"]
    C --> D["3. GreedyTracker<br/>(CPU → 轨迹与速度估计)"]
    D --> E["4. ConflictNet / TTC+DGT<br/>(NPU / CPU)"]
    E --> F["WebSocket 界面与<br/>实时冲突告警"]
```

完整端到端推理流程分为 4 个阶段：

1. **目标检测 (NPU)：** 4K 画面等比填充（letterbox）为 `384×640` 后输入 **YOLO26n**（在 FLUID 数据集 8 类目标上微调：`car`、`moped`、`bus`、`trailer`、`truck`、`pedestrian`、`tricycle`、`van`；量化为 **W8A16** 后模型仅 `3.2 MB`）。在 VENTUNO Q 上，`c_worker/npu_worker.c` 将模型常驻 NPU 内存，彻底消除逐帧重加载延迟。
2. **地面坐标映射 (CPU)：** 经 NMS 过滤后，检测框中心通过单应性矩阵（$H$）由二维图像像素坐标映射至实际路面物理坐标（单位：米）。
3. **多目标轨迹跟踪 (CPU)：** `GreedyTracker` 在连续帧间关联同一目标，构建运动轨迹并通过最小二乘线性回归平滑估算速度矢量。
4. **冲突风险预测 (NPU / CPU)：** 前端可实时切换几何基线规则（**TTC + DGT**）与自研深度网络 **ConflictNet**（固定张量形状 `(32, 12, 1, 5)` 的 4D `Conv2d` + `Linear` 结构，共 `4,833` 个参数，直接对 5 帧相对运动序列打分）。

---

## 快速开始

### 环境要求
- Python `>= 3.11`
- 推荐使用 [`uv`](https://docs.astral.sh/uv/) 包管理器，或使用 `pip`

### 1. 在 PC 上试运行 (ONNX CPU)

安装全部依赖并启动 Web 服务：

```bash
uv sync
uv run python web/server.py --backend onnx --port 8000
```

服务启动后，在浏览器打开 `http://localhost:8000`。

如需在本地准备全部 14 段 FLUID 视频，请将轨迹与冲突 CSV 放入 `data/fluid/sites/{FI,FIDRT,TI}/derived_data/`，随后运行：

```bash
uv run python scripts/prepare_fluid_web.py
uv run python scripts/download_fluid_web.py
uv run python scripts/prepare_traffic_analysis.py
```

第一条命令依据数据集坐标计算各视频单应性标定矩阵并准备冲突真值；第二条命令从 Figshare 下载 FI 与 TI 视频包（约 13.7 GB），支持校验与断点续传；第三条命令生成仪表盘所需的冲突、转向流向与信号灯检索索引。3 段 FIDRT 视频需置于 `data/fluid/video/` 或 `data/fluid/video/FIDRT/`。需注意，标定结果对齐 FLUID 坐标而非外部测绘，界面地图为 FLUID 无人机底图而非在线卫星图。

界面亦支持 **实时视频源** 中的浏览器摄像头与 `rtsp://` / `rtsps://` 流（RTSP 由服务端拉取；浏览器摄像头需在 localhost 或 HTTPS 下运行）。未配置摄像头单应性矩阵时系统仅执行检测与跟踪，填写像素到米的 3×3 变换矩阵（浏览器摄像头传输宽度为 640 px）后即可启用米制冲突分析。

### 2. 部署到 Arduino VENTUNO Q (NPU)

将运行代码与编译权重打包为 `dist/ventunoq_bundle.zip`：

```bash
uv run python scripts/package_for_ventunoq.py
```

将压缩包上传至 VENTUNO Q 开发板并解压，编译 C-QNN 常驻 Worker 后启动服务：

```bash
# 编译常驻 NPU 的 C-QNN Worker
cd c_worker && make && cd ..

# 使用 NPU 后端启动 Web 服务
python3 web/server.py --backend npu --port 8000
```

### 3. 通过 Qualcomm Device Cloud 部署

创建 QDC Interactive Shell + SSH 会话并将 `dist/ventunoq_bundle.zip` 上传至云端设备后执行：

```bash
unzip -o ventunoq_bundle.zip -d trafficintersect
cd trafficintersect
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
chmod +x scripts/qdc_setup.sh
./scripts/qdc_setup.sh
timeout 90s .venv/bin/python scripts/qdc_probe.py --backend npu
.venv/bin/python web/server.py --backend npu --host 127.0.0.1 --port 8000 --results-dir outputs/qdc-runs
```

`qdc_setup.sh` 会自动定位 QNN SDK 并编译 NPU Worker（若头文件位于自定义路径，请提前设置 `QNN_INC`）。通过 QDC Connect 页面提供的端口转发访问 Web 服务。公共数据存储桶为 [`bibocat/fluid-edgeai-dataset`](https://huggingface.co/buckets/bibocat/fluid-edgeai-dataset)，建议先下载单个片段测试 NPU，无需将全部 18 GB 拷入会话。在 Ubuntu 24.04 ARM64 / QAIRT 2.49 镜像上的实测步骤请参阅 [docs/qdc-ventunoq.md](docs/qdc-ventunoq.md)。

### 4. 命令行快速评估 (CLI)

```bash
uv run python scripts/run_ventunoq.py --backend onnx \
  --model models/yolo26n_fluid/best.onnx --source data/fluid/video/20250120_video.mp4
```

CLI 将每帧结果保存至 `--output-dir` 下的 `frames_*.jsonl`（Web 服务开启 `--results-dir` 时格式一致），记录来源、帧号、时间戳、图像尺寸、后端类型、各阶段耗时、NMS 后检测框、跟踪 ID 与冲突告警。

仅需测量耗时与检测框时可加上 `--no-render --max-frames 0`；若通过 SSH 传输轻量结果避免回传渲染图，可配合 `--stream-json`：

```bash
python3 scripts/run_ventunoq.py --backend npu --source clip.mp4 \
  --model models/yolo26n_fluid/yolo26n_fluid_w8a16.dlc \
  --no-render --stream-json --max-frames 0 > frames.jsonl
```

在本地使用 `scripts/replay_results.py` 根据已保存 JSONL 离线合成可视化视频：

```bash
python3 scripts/replay_results.py --source clip.mp4 \
  --results frames.jsonl --output replay.mp4
```

如需从本地直接将缩放后的模型尺寸张量通过 WebSocket 流式发送至 `/ws/infer`（详见 [docs/streaming.md](docs/streaming.md)）：

```bash
uv run python scripts/stream_video.py --url ws://127.0.0.1:8002/ws/infer \
  --source data/fluid/video/20250120_video.mp4 \
  --calib-json data/calibrations.json --require-npu
```

启动仅回放模式（不加载本地模型），可在浏览器 `/replay` 页面按时间戳回放 JSONL 结果，或通过隧道边流式分析 HF 数据桶视频边录制 JSONL：

```bash
uv run python web/server.py --replay-only --host 127.0.0.1 --port 8010
```

`pipeline_total` 统计预处理、检测推理、解码/NMS、目标跟踪与冲突分析之和（不含视频解码、绘制及网络传输开销）。

---

## 实验结果

所有模型均在 **FLUID** 数据集 `FI`、`FIDRT` 和 `TI` 三个交叉口的独立划分视频上完成训练与评测。

### 1. 车辆与行人检测 (`YOLO26n`)

COCO 预训练模型在航拍高空视角下几乎无法检出小目标。经 FLUID 数据集（`4,561` 张训练 / `806` 张验证 / `816` 张测试）微调 50 个 epoch 后，在 4 段独立测试视频（`24,501` 个标注框）上的表现如下：

| 指标 | COCO 预训练 | YOLO26n 微调后 | 说明 |
| :--- | :---: | :---: | :--- |
| **Recall（8 类汇总）** | `0.011` | **`0.864`** | 成功检出高空视角绝大多数交通参与者 |
| **Precision（8 类汇总）** | — | **`0.823`** | `car`: `0.911`，`moped`: `0.754` |
| **Recall (`car` / `moped`)** | `0.020` / `0.000` | **`0.965`** / **`0.828`** | 两类合计占实际交通流量的 >92% |
| **中心定位中位误差（4K）** | `8.7 px` | **`2.3 px`** | 路面投影中心精度提升约 3.8 倍 |

在 Qualcomm AI Hub（`Arduino VENTUNO Q`，20 张验证图 / 774 个标注框）上的量化与 NPU 延迟对比：

| 模型版本 | 文件大小 | NPU 延迟 | Recall | Precision | 评估结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| ONNX Float (CPU) | — | — | `0.804` | `0.722` | 未压缩浮点基线 |
| Float (`qnn_dlc`) | `10 MB` | `2.86 ms` | `0.802` | `0.718` | NPU 直接浮点推理 |
| **W8A16 (`qnn_dlc`，选用)** | **`3.2 MB`** | **`2.95 ms`** | **`0.804`** | `0.712` | 体积缩小 >3 倍，Recall 零损失 |
| W8A8（淘汰） | — | `1.69 ms` | `0.186` | `0.109` | 约 `2.5 px` 量化步长导致 `8×4 px` 电摩大量丢失 |

### 2. 轨迹跟踪 (`GreedyTracker`)

在 `20250120` 视频 `1,200` 帧上评估：默认参数（`2.5 m / 30 frames / 5`）为 **`144 / 198`** 个目标保持单一 ID（**`72.7%`**），逼近网格搜索最优结果（`3.5 m` 阈值下 `145 / 198`）。

### 3. 冲突预测：几何规则 vs. `ConflictNet`

在跨越 `FI` 与 `TI` 的 3 段干净测试视频（`FI_20250530_video-1`、`FI_20250530_video-2`、`TI_20250529_video-3`）上对比：

| 测试范围 | 方法 | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: |
| 3 路口测试集汇总 | 几何规则 (`TTC only`) | `0.0508` | `0.2215` | `0.0826` |
| 3 路口测试集汇总 | 几何规则 (`TTC + DGT`) | `0.0515` | **`0.2468`** | `0.0852` |
| 3 路口测试集汇总 | **ConflictNet (`th=0.5`)** | **`0.2545`** | `0.2247` | **`0.2387`** |

相比刚性外推规则，**ConflictNet** 直接从 5 帧相对运动轨迹学习冲突模式，将 Precision 提升至 **`TTC + DGT` 的 ~5 倍**、F1 提升至 **~2.8 倍**，且在 VENTUNO Q NPU 上评估 32 组车对仅耗时 **`0.091 ms`**（Qualcomm AI Hub Job ID `jgz61mzk5`）。

### 4. Qualcomm AI Hub 任务编号汇总 (`Arduino VENTUNO Q`, `qnn_dlc`)

- **YOLO26n（FLUID 8 类 — 记录于 [`models/yolo26n_fluid/aihub_jobs.json`](models/yolo26n_fluid/aihub_jobs.json)）：**
  - Float: Compile `jgdj1ojkg` | Profile `j5qjq3kmg` | Inference check `jpvjkvomp`
  - **W8A16（选用）：** Quantize `jp8lyz98g` | Compile `jgkjx3nop` | Profile `jgoj630d5` | Inference check `jpejmk105`
  - W8A8（对比实验，淘汰）：Quantize `jgoj63j45` | Compile `j5wj6qjjg` | Profile `j5mjx3rq5` | Inference check `jprz3eke5`
- **ConflictNet（记录于 [`models/conflict_net_kaggle/fluid-train-conflictnet-level-3.log`](models/conflict_net_kaggle/fluid-train-conflictnet-level-3.log)）：**
  - **W8A16:** Quantize `jgldjxw85` | Compile & Profile `jgz61mzk5` | Inference check `jp19rj125`

### 5. 全流水线处理速度对比

| 阶段 | ONNX CPU (PC) | NPU VENTUNO Q (AI Hub) |
| :--- | :---: | :---: |
| Detect (`YOLO26n W8A16`) | `190.08 ms` | **`2.95 ms`** |
| NMS | `19.47 ms` | *(运行于 CPU)* |
| Tracking | `4.47 ms` | *(运行于 CPU)* |
| ConflictNet (32 组车对) | `80.23 ms` | **`0.091 ms`** |
| **总耗时 / 帧率** | `294.25 ms` (**`3.40 FPS`**) | **满足摄像头 `10 FPS` 实时要求** |

*（说明：随仓库打包的所有权重文件均 `< 10 MB`；原始 13.7–18 GB FLUID 视频不随仓库存放，请通过 `scripts/download_fluid_web.py` 或 [`bibocat/fluid-edgeai-dataset`](https://huggingface.co/buckets/bibocat/fluid-edgeai-dataset) 获取。）*

---

## 参考来源与团队自研部分

- **复用的开源组件与公开基础设施：**
  - Ultralytics `YOLO26n` 基础架构用于微调；`qai-hub` CLI/SDK 用于量化、编译及云端硬件性能测量。
  - VENTUNO Q 预装的 Qualcomm QNN 运行时库与头文件（`libQnnHtp.so`、`/usr/include/QNN`）。
  - **FLUID** 城市信号交叉口数据集（`FI`、`FIDRT`、`TI`）提供的原始视频、轨迹/冲突标注、基础单应性矩阵及无人机底图。
- **团队完全自主设计与编写的部分：**
  - 数据集处理、8 类 `YOLO26n` 微调训练及静态分离双输出 ONNX 导出流程（`scripts/finetune_yolo.py`、`scripts/aihub_deploy.py`）。
  - 自主设计与训练 **`ConflictNet`**（12 维平移旋转不变特征、静态 `(32,12,1,5)` 4D `Conv2d` + `Linear` 网络共 `4,833` 参数）及 `TTC` / `TTC+DGT` 规则基线（`src/core/conflict_net.py`、`notebooks/05_train_conflict_net.ipynb`）。
  - 完整推理框架 `src/core/`（`pipeline.py`、`tracker.py`、`conflict.py`、`schema.py`）与渲染/性能分析模块（`overlay_renderer.py`、`latency_profiler.py`）。
  - 通过二进制管道保持 NPU 常驻推理的 C-QNN Worker（`c_worker/npu_worker.c`、`c_worker/qnn.h`、`c_worker/Makefile`）与 QDC 部署脚本。
  - `FastAPI + WebSocket` 实时监控前端、6 标签 Traffic Engineering 界面、`1.75x` 冲突裁剪告警卡片及流式/回放工具链（`web/`、`scripts/stream_video.py`、`scripts/replay_results.py`）。
  - 11 页答辩演示幻灯片及演讲与 Q&A 文档（`slides/`、`scripts/generate_slides.py`）。

---

## 目录结构

```text
TrafficIntersect-EdgeAI/
├── c_worker/                 # 常驻 NPU 的 C-QNN Worker (npu_worker.c, qnn.h, Makefile)
├── configs/                  # YAML 模型路径、设备与性能分析配置 (default.yaml)
├── data/                     # 示例视频、单应性矩阵 (calibrations.json)、GT 标注与上传目录
├── demo/                     # 3 路口合并演示视频 (demo_3intersections.mp4) 与动图 (demo_preview.gif)
├── docs/                     # 技术文档 (detector_finetune.md, ct2_observations.md, qdc-ventunoq.md)
├── models/                   # YOLO26n 与 ConflictNet 权重 (.pt, .onnx, .dlc) + aihub_jobs.json
├── notebooks/                # AI Hub 编译测试、训练、演示导出与评估 Notebook
├── scripts/                  # 训练、AI Hub 量化、CLI 评测与 VENTUNO Q / 提交打包脚本
├── slides/                   # 答辩幻灯片 (.pptx, .pdf, .tex) 与演讲脚本及 Q&A (talk_script.md)
├── src/                      # 核心代码模块：
│   ├── core/                 #   pipeline.py, tracker.py, conflict.py, conflict_net.py, schema.py
│   ├── config_loader.py      #   YAML 配置解析器
│   ├── frame_reader.py       #   视频与摄像头帧读取器
│   ├── overlay_renderer.py   #   检测框、轨迹线、红色冲突区域与 1.75x 裁剪绘制
│   ├── latency_profiler.py   #   分阶段延迟统计工具
│   └── evaluation_report.py  #   评估指标与报告生成器
├── web/                      # FastAPI + WebSocket 服务端 (server.py) 与前端仪表盘
├── LICENSE                   # Apache License 2.0 开源协议
├── pyproject.toml            # uv 项目依赖配置
├── requirements.txt          # pip 兼容依赖列表
├── README.md                 # 越南语说明文档
├── README.en.md              # 英文说明文档
└── README.zh.md              # 简体中文说明文档
```

---

## License

**TrafficIntersect-EdgeAI** 项目源代码采用 **Apache License 2.0** 开源协议发布 — 详情请见 [LICENSE](LICENSE)。**FLUID** 数据集及第三方组件（`Ultralytics YOLO`、`Qualcomm AI Hub / QNN SDK`）仍需遵循其各自的许可协议与引用规范。

---

## Citation

本项目使用了 **FLUID** 数据集（*A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories*）。如您使用该数据集或参考相关研究成果，请引用以下文献：

```bibtex
@article{Chen2026,
  author = {Chen, Yiyang and Wu, Zhigang and Zheng, Guohong and Wu, Xuesong and Xu, Liwen and Tang, Haoyuan and He, Zhaocheng and Zeng, Haipeng},
  title = {A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories},
  journal = {Scientific Data},
  year = {2026},
  volume = {},
  number = {},
  pages = {},
  doi = {10.1038/s41597-026-07110-9},
  url = {https://doi.org/10.1038/s41597-026-07110-9},
  issn = {2052-4463},
  note = {Accepted: 2026-03-19}
}

@article{Chen2025,
author = "Yiyang Chen and Zhigang Wu and Guohong Zheng and Xuesong Wu and Liwen Xu and Haoyuan Tang and Zhaocheng He and Haipeng Zeng",
title = "{FLUID: A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories}",
year = "2025",
month = "8",
url = "https://figshare.com/articles/dataset/FLUID_A_Fine-Grained_Lightweight_Urban_Signalized-Intersection_Dataset_of_Dense_Conflict_Trajectories/29974954",
doi = {10.6084/m9.figshare.29974954.v1}
}

@article{chen2025fluid,
  title = {FLUID: A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of Dense Conflict Trajectories},
  author = {Chen, Yiyang and Wu, Zhigang and Zheng, Guohong and Wu, Xuesong and Xu, Liwen and Tang, Haoyuan and He, Zhaocheng and Zeng, Haipeng},
  journal = {arXiv preprint arXiv:2509.00497},
  year = {2025},
  note = {Guangdong Provincial Key Laboratory of Intelligent Transportation Systems, Sun Yat-sen University},
  url = {https://arxiv.org/abs/2509.00497}
}
```
