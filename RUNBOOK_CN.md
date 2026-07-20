# LongCat-Image-Edit（Ascend 910B）运行手册

本手册可直接交给公司内部 agent 执行。目标是新建隔离环境，先完成标准版 LongCat-Image-Edit 的单卡编辑，再逐步扩大为 1/2/4/8 张 910B 的独立并发测试。

## Agent 工作边界

- 不修改或卸载任何既有 Python/conda 环境，不修改 CANN、Driver 或 Firmware。
- 不下载或替换模型权重；使用用户已给定的本地模型目录。
- 不做 DDP、模型切分、VAE/“解码分卡”、overlap、量化、`torch.compile` 或 flash-attention 改造。
- 遇到 Driver/Firmware/CANN 不兼容时停止，并回报完整命令输出；这需要管理员处理。

## 需要用户提供的路径

```bash
export KIT_DIR=/data/longcat-kit                 # 本仓库中的 longcat_ascend_8npu 目录
export MODEL_PATH=/data/models/LongCat-Image-Edit
export CANN_HOME=/usr/local/Ascend/ascend-toolkit/latest
```

在 `$KIT_DIR/assets/source.png` 放一张真实输入图。任务清单位于 `tasks/edit_tasks.jsonl`；可按业务图片和 prompt 修改，但文字生成的目标文本必须保留在中英文引号中。

## 0. 收集基线（先不要安装）

```bash
source "$CANN_HOME/set_env.sh"
npu-smi info
python3 -V
which python3
```

将输出保存到工单/日志。确认应有 8 张 910B，并确认 CANN 环境变量可加载。

## 1. 新环境与混合联网安装

优先让 pip 下载应用层依赖；只有网络失败的包才手动下载对应 Linux/Python 3.10 wheel，放入一个本地目录后重试。

先获取与服务器 **CPU 架构、CANN 版本、Python 3.10** 一致的官方 wheel：`torch 2.4.0`、`torch_npu 2.4.0.post2`、`torchvision 0.19.0`。设定其目录和准确文件名：

```bash
export WHEEL_DIR=/data/ascend-wheels
export TORCH_WHEEL=<实际的torch-2.4.0-cp310-...whl>
export TORCH_NPU_WHEEL=<实际的torch_npu-2.4.0.post2-cp310-...whl>
export TORCHVISION_WHEEL=<实际的torchvision-0.19.0-cp310-...whl>

cd "$KIT_DIR"
bash env/install_env.sh
conda activate longcat-edit-npu
```

默认没有设置 `OFFLINE_WHEEL_DIR`，因此 `requirements-app.txt` 中的 Diffusers、Transformers、Accelerate、Hugging Face Hub 等会由 pip 正常下载。

若某一个包的 pip 下载失败：在有外网的机器下载该包及依赖 wheel，传至 `/data/pip-cache`，然后只重试应用层安装：

```bash
python -m pip install --find-links /data/pip-cache -r requirements-app.txt
python -m pip check
```

只有网络完全不可用时，才设置 `OFFLINE_WHEEL_DIR=/data/pip-cache` 后重新运行 `env/install_env.sh`。

## 2. 四级预检

```bash
cd "$KIT_DIR"
source "$CANN_HOME/set_env.sh"
conda activate longcat-edit-npu
python scripts/verify_environment.py --model-path "$MODEL_PATH" --all-devices
```

预检成功的输出应包含 `"ok": true`、`"npu_devices": 8`，以及 pipeline components。失败处理：

- `imports`：提交 `python -m pip show torch torch-npu diffusers transformers accelerate numpy` 和 `python -m pip check` 输出；不要在旧环境试装。
- `npu_bf16_matmul`：提交 `npu-smi info`、CANN 路径和完整 traceback；停止后续测试。
- `local_pipeline_load`：确认 `MODEL_PATH` 是完整模型根目录、没有遗漏 config/transformer/text_encoder/VAE 文件，并回报目录树和 traceback。

## 3. 先跑一张卡

```bash
cd "$KIT_DIR"
export MODEL_PATH=/data/models/LongCat-Image-Edit
STAGES=1 bash run_staged_benchmark.sh
```

成功后检查：

- `output/1workers/01_attribute/43.png` 已生成。
- 相邻的 `.json` 中 `ok` 为 `true`，`physical_device` 正确，且记录了耗时和 NPU 内存。
- `output/1workers/worker-0.log` 没有 traceback。

重复单卡验证可复现性：

```bash
STAGES=1 OUTPUT_ROOT=output/repeat-a bash run_staged_benchmark.sh
STAGES=1 OUTPUT_ROOT=output/repeat-b bash run_staged_benchmark.sh
```

## 4. 扩展到八卡

只有单卡成功后执行：

```bash
cd "$KIT_DIR"
bash run_staged_benchmark.sh
```

脚本依次运行 1、2、4、8 个独立 worker，每个 worker 在一张完整 NPU 上加载整套 BF16 pipeline；不建立分布式通信组。失败会停止在当前阶段，保留每个 worker 的日志及 JSON 元数据。

最终汇总在 `output/<N>workers/summary.json`。验收条件：8 条任务各生成一张 PNG；`failed` 为 0；8 个任务的 `physical_device` 分别落在 0–7；人工检查编辑效果和非编辑区域保持情况。

## 5. 必须回报的信息

发生任何失败时，agent 应一次性回报以下内容，避免反复猜版本：

```bash
npu-smi info
python -V
python -m pip check
python -m pip show torch torch-npu torchvision diffusers transformers accelerate numpy
env | grep -E 'ASCEND|CANN|LD_LIBRARY_PATH|PATH'
```

并附失败命令、完整 traceback、对应 `worker-*.log` 与失败任务的 `.json`。
