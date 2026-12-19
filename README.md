<p align="center">
  <img src="docs/images/fenosuite.png" width="88" height="88" alt="FenoSuite 图标">
</p>

<h1 align="center">FenoSuite</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-blue.svg" alt="GNU GPLv3"></a>
</p>

<p align="center">
  <strong>植物根系表型分析桌面软件</strong><br>
  标注根系图像，训练分割模型，在原图上校正根系路径并导出测量结果。
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#运行示例">运行示例</a> ·
  <a href="#分析流程">分析流程</a> ·
  <a href="#模型训练">模型训练</a> ·
  <a href="#技术栈">技术栈</a> ·
  <a href="#常见问题">常见问题</a>
</p>

![FenoSuite 冠根识别界面，彩色路径叠加在幼苗原图上，下方列出每条冠根的长度、直径和侧根数](docs/images/crown-roots.jpg)

<p align="center"><sub>冠根识别 · 在原图上核对各条冠根及其侧根，选中列表中的根可高亮对应路径。</sub></p>

FenoSuite 支持 Windows、macOS 和 Linux，提供中文与英文界面。**已有根系掩码时，可以直接在 CPU 上测量根长、直径和分支角度。** 手头只有照片时，可以先人工标注，或用训练好的模型批量生成掩码。

## 快速开始

推荐使用 [Conda 环境](environment.yml) 中的 Python 3.12。在终端执行以下命令。

```bash
git clone --branch codex/public-release https://github.com/roywhite98/FenoSuite.git
cd FenoSuite
conda env create -f environment.yml
conda activate plant_phenotype
python run.py
```

首次启动默认显示英文。点击右上角 **English**，选择 **中文**。下次启动会沿用该设置。

<details>
<summary>已有 Python 环境，或需要配置 GPU</summary>

在仓库根目录运行以下命令。[桌面依赖](requirements.txt) 已包含 [训练依赖](requirements-server.txt)。

```bash
python -m pip install -r requirements.txt
python run.py
```

普通训练和分割可使用 CPU。若要用 NVIDIA GPU 加速，请按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 选择适配本机的 PyTorch 和 TorchVision，然后运行 `python scripts/check_cuda.py` 检查 CUDA。

</details>

## 运行示例

用仓库内的合成掩码验证安装。无需新建数据集、下载权重或准备原图。

1. 打开 **双子叶根系**（Dicot Roots），点击 **选择掩码**（Open mask）。
2. 选择 [`tests/fixtures/root_masks/main_with_lateral.png`](tests/fixtures/root_masks/main_with_lateral.png)，保留默认参数，点击 **一键分析**（Analyze roots）。
3. 在画布上找到红色主根和蓝色一级侧根，切换到下方 **统计**（Stats）。主根长约 **50.83 px**，侧根数为 **1**，侧根总长约 **16.08 px**。
4. 点击 **导出 XLSX** 查看逐根测量表。若要稍后继续编辑，点击 **保存 JSON**，下次从 **打开文档** 恢复。

<details>
<summary>查看示例运行结果</summary>

![合成掩码上的主根和一级侧根，以及下方统计表中的长度和侧根数量](docs/images/dicot-example.png)

</details>

## 分析流程

```mermaid
flowchart LR
    A[多株照片] -->|ROI 裁剪| B[单株照片]
    B -->|标注或分割| C[根系掩码]
    C --> D[冠根识别]
    C --> E[双子叶根系]
    D --> F[复核与标定]
    E --> F
    F --> G[统计与导出]
```

| 手头的数据 | 从哪里开始 | 可以得到什么 |
| --- | --- | --- |
| 多张原图和配对掩码 | **数据集** → 导入、校验、划分 | 可在各页面共用的样本和类别表 |
| 待标注的照片 | **数据标注** → 笔刷、区域增长或 SAM2 点提示 | 像素级类别掩码 |
| 已标注的训练样本 | [**模型训练**](#模型训练) → 普通训练、自动训练或目标检测 | 可复用的分割或检测权重 |
| 同一张照片中的多株植物 | **ROI** → 手动框选或自动检测 | 每株的原图、配对掩码和原图坐标 |
| 已训练的 `best_model.pth` | **图像分割** → 单张预览、批量分割 | 掩码、可选概率图和不确定性分数 |
| 同一茎基发出的多条根轴 | **冠根识别** → 自动追踪或圈选茎基 → 分析主侧根 | 各条冠根的路径与侧根附着关系 |
| 具有一条主根的单株掩码 | **双子叶根系** → 一键分析 | 主根、一级侧根、分支区长度和侧根密度 |
| 各模块生成的测量表 | **统计数据** → 按来源和样本筛选 | 可复制的表格或 Excel 文件 |

> [!WARNING]
> 批量分割时，**写回当前数据集** 会覆盖预测成功样本的现有掩码，包括人工标注。要保留原标注，请选 **另存为新数据集** 或 **不入库**。写回的样本标为「预测」，默认不参与训练。

<details>
<summary>导入、标注与切块</summary>

- **导入配对图像**时，同一目录可用 `plant.jpg` 和 `plant_mask.png`，分目录可用 `images/plant.jpg` 和 `masks/plant.png`。导入时检查像素值映射，确认后软件会将图像复制到工作区。
- 在标注顶栏**选择或新增类别**。笔刷、油漆桶、大津法、区域增长和 SAM2 都写入当前类别。每个像素只保留一个类别，橡皮将其恢复为背景 0。按 `[` 或 `]` 调整笔刷，按 `Ctrl+Z` 撤销，按 `Ctrl+S` 保存。
- 数据集将掩码保存为**类别编号图**。单独打开的图像默认保存为 `<原图名>_mask.png`，单前景使用 0/255，多类别保留类别编号、名称和颜色。编号超过 255 时使用 16 位 PNG。实例掩码可直接用于检测训练，编辑语义标签或训练语义分割模型前，请先在「数据集」页转换格式。
- 使用**批量切块**时，软件保留已有的 `train`、`val`、`test` 划分，行列从 0 开始。输出根目录选 `workspace/datasets/` 可让切块出现在数据集列表中。「拼接还原」时选择包含 `meta.json` 的切块目录，再选对应原图。

</details>

<details>
<summary>多株框选与 ROI 导出</summary>

用鼠标左键拖动框选，按住 `Shift` 可在已有框中新增选框。拖动角点调整范围，按 `Delete` 删除，`Ctrl+Z` 撤销，`Ctrl+Y` 重做。切换图像时，同一会话内保留选框。

自动框选可用本项目的 `best_detector.pth` 或已有的 YOLO 检测权重。重新检测时保留手动框和已调整的框，未检出目标时保留全部框。

点击「导出全部 ROI」后，软件会在新目录逐框保存原图裁片和可选的同尺寸掩码。`rois.json` 记录来源、坐标、类别、置信度及修改标记。以原图左上角为原点，坐标从 0 开始，右边界和下边界不包含在裁片内。

</details>

<details>
<summary>分割预览与人工复核</summary>

载入分割权重后，软件会从检查点读取模型配置和类别表。先在一张原图上运行预览，再批量处理。左右方向键可以切换原图，软件会跳过 `*_mask` 文件。

如果细根漏检，可以调低分割阈值。如果背景杂点过多，可以提高最小连通域面积。面积设为 0 时关闭过滤。修改参数后重新预览，或点击「恢复权重默认值」。

大图默认按原尺度滑窗预测，窗口重叠 25%，用平滑权重融合重叠区。批量预测会记录不确定性分数，入库后可以优先复核高分样本。人工校正后，可用 `hitl_finetune.yaml` 微调模型。该配置默认关闭伪标签训练。

</details>

### 根系校正与测量

- **自动追踪冠根**需要与掩码对齐的同尺寸原图。只有掩码时，选择「圈选茎基」。默认用 3 × 3 椭圆核闭运算，并移除小于 50 px² 的连通区域。调整去噪参数后需重新追踪，源掩码保持不变。
- **双子叶根系**默认根颈在上，断口连接上限为 8 px，最短侧根为 5 px。可指定根颈、途经点和根尖，黄色虚线表示可切换的备选路径。已归属总根长包含桥接段，全掩码骨架总长包含游离段且不含桥接段。
- **手动补画**时，进入「绘制冠根」或「绘制主根」，沿生长方向逐点单击。按住 `Shift` 在同一条根上点两处，可沿掩码自动延伸。分叉处可以补点，`Enter` 确认，`Backspace` 回退，`Esc` 取消。
- 软件默认按像素测量。**导出前**，可输入比例尺并点击「应用标定」，或用直线测距标定。CSV 提供逐根数据，XLSX 包含节点、附着关系和汇总表。SVG 和 PNG 用于展示，JSON 保存可编辑路径。

> [!NOTE]
> 根径根据掩码距离变换估算，表面积与体积采用分段圆柱近似。密集交叉和断裂处请对照原图复核。中位直径低于 3 px 时，根径和相关估算值的误差可能较大。

## 模型训练

在「模型训练」中选择任务，再选择本地或 SSH 远程执行。每次新实验建议使用独立的保存目录，以免覆盖同名权重。

| 任务 | 适用场景 | 主要产物 |
| --- | --- | --- |
| 普通训练 | 选定一个分割模型，训练、续训或微调 | `best_model.pth`、`last.pth` |
| 自动训练 | 在同一数据划分上比较候选模型，再精训最佳模型 | `best/best_model.pth`、`leaderboard.json`、`report.html` |
| 目标检测 | 用 Faster R-CNN 定位同图中的多株植物 | `best_detector.pth`、`last_detector.pth`、`detection_history.json` |

> [!IMPORTANT]
> **本地自动训练**要求当前 CUDA 设备至少有 **32 GiB 空闲显存**。预检、启动或恢复时显存不足会停止任务。普通训练、目标检测和 SSH 远程训练不受此门槛限制。

<details>
<summary>普通训练与微调</summary>

1. 从 [YAML 配置目录](plant_phenotype/resources/configs/) 选择模型。默认 [U-Net + ResNet-50](plant_phenotype/resources/configs/unet.yaml) 使用 ImageNet 预训练编码器和 512 × 512 图像块。
2. 「数据来源」留空时使用当前数据集的已标注样本，也可以选择外部配对目录。软件自动识别类别，背景固定为 0，前景编号可以不连续。多类别验证分别计算各前景类的 Dice 和 IoU，再取平均。
3. 选择保存目录，点击「开始训练」。中断后用 `last.pth` 继续训练。需要从已有模型开始新实验时，勾选「仅加载权重微调」。
4. 在「图像分割」中加载 `best_model.pth`，检查未参与训练的样本。

</details>

<details>
<summary>自动训练、断点恢复与命令行</summary>

1. 至少准备两份人工标注。切块数据应按原图划分，防止同一原图的相邻切块同时进入训练集与验证集。自动划分至少需要两张不同的原图。外部目录缺少来源记录时，请提前划分。
2. 点击「预检」。软件从训练集估计前景比例和形态，检查权重并评估显存、批量大小及耗时。SSH 模式在本地分析掩码、在服务器上测速，确认训练时再上传清单内的图像和掩码。
3. 在「候选模型与排名」选择 U-Net、U-Net++、SegFormer B2、MobileSAM 或 DeepLabV3+。细长结构默认以 clDice 评估中心线连通性，其他结构使用 Dice。可统一指标或逐个调整 YAML。
4. 点击「确认并训练」。三轮筛选的基础预算分别为 200、500、1000 步，每轮至少覆盖 5、8、12 个 epoch。晋级线附近仍在改善时可延长一次。最佳模型默认最多精训 200 个 epoch，测试集仅用于最终评估。
5. 在 `workspace/runs/auto_<时间戳>/` 查看报告、排名和 `compare/` 对比图。若有次优模型，另存 `best/runner_up.pth`。

每步累计 8 个样本。物理批量由预检确定，可选 1、2、4、8，DeepLabV3+ 至少为 2。显存溢出时减半重试。筛选每 25 步、精训每 10 步验证一次，阶段结束时也会验证并保存断点。

停止后点击「继续上次自动训练」并选择原任务目录，从最近一次验证恢复。尚未保存的训练步会重做。SSH 模式选择「断开跟踪」可让远端继续训练，之后选择「接管远端任务」并打开含 `remote.json` 的本地任务目录。请保留原数据和远端任务目录。

使用命令行时，在仓库根目录下新建 `workspace/runs/auto_demo/plan.json`，写入 `{"data_root": "D:/datasets/roots"}`，将路径替换为实际数据目录。执行预检后检查 `preflight.json`，如需修改候选模型或参数，在首次训练前编辑 `plan.json` 的 `configs` 字段。

```bash
python -m plant_phenotype.training.auto.run --plan workspace/runs/auto_demo/plan.json --profile-only
python -m plant_phenotype.training.auto.run --plan workspace/runs/auto_demo/plan.json
```

中断后，在第二条命令末尾加上 `--resume` 再运行。

</details>

<details>
<summary>目标检测与多株标注</summary>

「模型训练 → 目标检测」使用 TorchVision 的 Faster R-CNN（ResNet-50 FPN）。默认配置为 `fasterrcnn.yaml`，有缓存时加载 ImageNet 骨干权重，否则从头训练。

| 输入标注 | 转框方式 |
| --- | --- |
| 实例掩码 | 每株一个实例，同一实例的断开部分仍属于同一框 |
| 语义掩码 | 默认每类一个整体框。同类多株相互分离时可选「每个连通区域一个框」，断根可能被拆成多个框。`data.min_area` 控制最小前景面积 |
| YOLO 标签 | 每行依次为类别编号、归一化中心点 x、y 和宽、高。可以在 `data.yaml` 设置 `names` |

支持 `images/train/a.png` 配对 `labels/train/a.txt`，也支持 `train/images/a.png` 配对 `train/labels/a.txt`。空标签文件表示已确认无目标，缺失标签文件的图像会跳过。

训练集与验证集各需至少一个目标框。没有验证集时，软件按固定随机种子划出约 20% 验证。训练日志报告 mAP@0.5，默认保存到 `workspace/runs/detection/`。

在「图像分割 → 目标检测」载入最佳权重，预览并调整置信度和 IoU 去重阈值。每次批量检测都会创建 `detections_<时间戳>/`，输出标框 PNG、逐图 JSON 和 `boxes.csv`，并保留原分割掩码。

</details>

<details>
<summary>SSH 远程训练</summary>

1. 在 Linux 服务器上准备好可用的 Python 和 PyTorch 环境。无需部署桌面端。
2. 选择「SSH 远程」，在「连接」中填写 `ssh -p 2222 user@host` 形式的登录命令或主机地址，填写密码或选择私钥。
3. 「远端 Python」指定已安装 PyTorch 的解释器，「远端目录」选择有足够空间的数据盘。点击「测试连接」，检查 GPU 与依赖。可勾选「自动安装缺少的依赖」。
4. 开始训练后，客户端通过 SFTP 上传所需代码、数据和配置，跟踪后台日志，结束后下载权重等结果。网络中断时远端进程继续运行。点击「停止」会终止训练。

</details>

<details>
<summary>可选模型与额外依赖</summary>

| 功能 | 准备工作 |
| --- | --- |
| SAM2.1 点提示标注 | 默认读取 `workspace/weights/` 中配套的 `sam2.1_hiera_base_plus.encoder.onnx` 和 `sam2.1_hiera_base_plus.decoder.onnx`。缺少完整权重对时使用 `~/.cache/plant_phenotype/sam2_onnx/`，缓存缺失时按 [配置](plant_phenotype/resources/configs/sam2_weights.yaml) 下载。可用 `PLANT_PHENO_SAM2_CACHE` 优先指定目录 |
| MobileSAM 整图分割 | 源码随项目提供。将 [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) 的 `mobile_sam.pt` 放入 `workspace/weights/`，或修改 [模型配置](plant_phenotype/resources/configs/mobile_sam.yaml) |
| DINOv3 + MLP | 在实际运行模型的本机或远端环境执行 `python -m pip install transformers` |
| YOLO 检测 | ROI 支持 YOLOv8 / YOLO11 Detect 单输入 ONNX，输出为 `[1, 4 + 类别数, N]` 或 `[1, N, 6]`。加载可信的 Ultralytics `.pt` 检测权重需另装 `python -m pip install ultralytics` |

</details>

## 技术栈

桌面端通过 [`PlatformApp`](plant_phenotype/app/plugin_api.py) 注册内置页面和工具。各页面共享当前数据集，耗时任务由 [`QtTaskRunner`](plant_phenotype/app/task_runner.py) 在后台线程执行，通过 Qt 信号回传日志、进度和结果。

| 模块 | 核心技术 | 实现重点 |
| --- | --- | --- |
| [桌面交互](plant_phenotype/gui/) | PyQt6、QGraphicsView、QPainter | 像素图层、矢量路径编辑、异步读图与缓存 |
| [标注](plant_phenotype/annotation/) | NumPy、OpenCV、Pillow、ONNX Runtime | 大津阈值、连通区域填充、SAM2 图像特征缓存 |
| [模型构建](plant_phenotype/models/build_model.py) | PyTorch、segmentation-models-pytorch、timm | 按 YAML 或检查点构建 CNN、Transformer 及组合模型 |
| [训练](plant_phenotype/training/) | Albumentations、AdamW、CUDA AMP、Paramiko | 数据增强、混合精度、模型筛选、SSH 任务管理 |
| [分割推理](plant_phenotype/segmentation/predict.py) | PyTorch、OpenCV | 滑窗融合、翻转增强、连通域过滤和不确定性估计 |
| [检测](plant_phenotype/detection/)与 [ROI](plant_phenotype/roi/) | TorchVision、Faster R-CNN、YOLO | 掩码转框、重叠框去重、原图与掩码同步裁剪 |
| [根系分析](plant_phenotype/root_phenotype/) | scikit-image、SciPy、NetworkX | 骨架化、距离变换、稀疏图寻路、根尖匹配与拓扑分析 |
| [测量与导出](plant_phenotype/root_phenotype/vector/metrics.py) | NumPy、pandas、openpyxl、SQLite | 沿中心线计算弧长、分支角和侧根密度，保存统计表 |

<details>
<summary>分割模型与训练策略</summary>

- [模型工厂](plant_phenotype/models/build_model.py) 提供 18 个分割模型入口，包括 U-Net、U-Net++、FPN、DeepLabV3+、SegFormer、Swin-FPN、MobileSAM 和 DINOv3 + MLP。自动训练从其中 5 种模型中筛选。
- [模块化配置](plant_phenotype/resources/configs/modular.yaml) 可组合编码器、上下文模块、特征融合方式和解码器，便于对比不同网络结构。
- [分割损失](plant_phenotype/training/losses.py) 支持二值 BCE + Dice 和多类别交叉熵 + Dice。对细根可加入软骨架 clDice，减少训练目标只关注区域重叠、忽略中心线断裂的问题。

</details>

<details>
<summary>根系追踪算法与数据结构</summary>

- 冠根分析从茎基附近的出口出发，在加权骨架图上运行多源 Dijkstra，筛选通向根尖的路径。
- 双子叶分析用 cKDTree 将用户标记定位到附近骨架点，再用考虑转向、粗细变化和断口代价的有向边搜索选择主根。侧根分析通过最小权二分匹配分配根尖。
- [矢量文档](plant_phenotype/root_phenotype/vector/models.py) 保存中心线节点、直径、父根附着点和复核状态。修改节点后，软件按更新后的几何重新计算指标。
- NetworkX 主要用于通用根系拓扑分析。旧版「根系表型」和「根系表型 beta」页面默认隐藏，当前入口为「冠根识别」和「双子叶根系」。

</details>

### 工作区与数据

默认工作区为仓库根目录的 `workspace/`。环境变量 `PLANT_PHENOTYPE_WORKSPACE` 可重定向数据集和统计库等工作区路径。YAML 中的相对路径按启动目录解析。

| 路径 | 内容 |
| --- | --- |
| `datasets/<id>/` | [数据集清单](plant_phenotype/datasets/schema.py) `dataset.json`、样本索引 `samples.json`、原图、掩码和可选概率图 |
| `weights/` | 手动放入的预训练权重 |
| `runs/` | 训练检查点、指标、曲线和自动训练报告 |
| `outputs/` | 预测和分析结果，具体位置由导出设置决定 |
| `statistics/tables.sqlite3` | 按来源、样本和表类型更新的统计表 |

工作区内容默认由 Git 忽略。请单独备份原始数据、人工标注、编辑文档和训练权重。

## 常见问题

| 现象 | 排查方法 |
| --- | --- |
| 启动时缺少模块 | 激活 `plant_phenotype` 环境，在仓库根目录重新执行 `python -m pip install -r requirements.txt` |
| Windows 安装时提示需要编译 `stringzilla` | 优先使用项目提供的 Python 3.12 环境。若仍需本地编译，可安装 [Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) |
| CUDA 不可用 | 运行 `python scripts/check_cuda.py`，检查当前解释器中的 PyTorch 构建与显卡驱动。SAM2 使用 ONNX Runtime，独立选择执行设备 |
| Windows 训练卡在加载数据 | 在分割训练 YAML 的 `train` 下将 `num_workers` 设为 `0`，改用单进程加载 |
| 模型加载失败 | 确认文件可读，分割选 `best_model.pth`，检测选 `best_detector.pth`。检查训练和推理环境是否兼容 |
| 远端连接超时或找不到 PyTorch | 先用相同 SSH 命令在终端确认连接，再用远端 `which python` 核对解释器 |
| 大图分析慢或内存不足 | 先按单株裁剪 ROI，检查掩码中的孤立噪点。若缩放图像，请同步调整比例尺 |

## 参与开发

按[快速开始](#快速开始)创建环境后，在仓库根目录安装可编辑包并运行测试。

```bash
python -m pip install -e .
python -m unittest discover -s tests
```

页面与工具放在 [内置插件目录](plant_phenotype/app/plugins/)，共享控件放在 [gui](plant_phenotype/gui/)，算法放在相应的业务模块。请遵循 PEP 8，为新增功能补充类型标注、文档和[测试](tests/)。

欢迎通过 [Issues](https://github.com/roywhite98/FenoSuite/issues) 讨论新功能或反馈问题。报告问题时请附上操作系统、Python 版本、复现步骤和报错信息。提交修复时请关联相应 Issue。

## 许可证

FenoSuite 采用 [GNU 通用公共许可证第 3 版（GPLv3）](LICENSE)，对应的 SPDX 标识为 `GPL-3.0-only`。

随项目提供的第三方代码保留其原有许可声明，详见 [MobileSAM 的 Apache 2.0 声明](plant_phenotype/vendor/mobile_sam/NOTICE.txt)。

[返回快速开始](#快速开始)
