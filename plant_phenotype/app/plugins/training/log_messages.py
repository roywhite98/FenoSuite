"""Localize known training messages at display time. SSH stdout is plain text."""
from __future__ import annotations

import re

from plant_phenotype.gui.i18n import language, tr


# Match whole messages only. Captured paths, hostnames and metrics are data.
_MESSAGES = {
    "本地自动训练至少需要 {} GiB 空闲显存，当前可用 {} MiB。请释放显存或改用 SSH 远程训练。":
        "Local AutoTrain requires at least {} GiB of free VRAM. {} MiB available. Free up GPU memory or use SSH training.",
    "已连接 {}": "Connected to {}",
    "正在远端安装: {}": "Installing on the server: {}",
    "提示: 远端缺少 {}，训练曲线图将无法生成": "Missing on the server: {}. Training plots will be skipped.",
    "远端任务目录: {}": "Remote job folder: {}",
    "正在打包数据目录…": "Packing the data folder…",
    "上传训练代码（{} MB）…": "Uploading training code ({} MB)…",
    "上传数据（{} MB）…": "Uploading data ({} MB)…",
    "上传继续训练权重（{} MB）…": "Uploading checkpoint ({} MB)…",
    "训练代码已上传 {}%": "Training code uploaded: {}%",
    "数据已上传 {}%": "Data uploaded: {}%",
    "继续训练权重已上传 {}%": "Checkpoint uploaded: {}%",
    "远端训练已启动（断开连接不会中断训练）": "Remote training started. Training will continue if disconnected.",
    "已终止远端训练进程": "Remote training stopped.",
    "远端训练已停止，已有产物保留在: {}": "Remote training stopped. Existing results remain on the server: {}",
    "无法确认远端训练已停止，请检查任务目录: {}": "Could not confirm that training stopped. Check the remote job folder: {}",
    "未能终止远端训练进程，可登录服务器检查: {}": "Could not stop remote training. Check the server: {}",
    "下载训练产物（{} 个文件）到 {}": "Downloading training results (files: {}) to {}",
    "缺少 SSH 连接地址": "Missing SSH address.",
    "SSH 参数 {} 缺少取值": "Missing value for SSH option {}.",
    "未找到主机地址，示例：ssh -p 2222 root@192.168.1.100，或只填服务器 IP":
        "Enter a hostname, IP address or SSH command such as ssh -p 2222 root@192.168.1.100.",
    "主机地址为空": "The hostname is empty.",
    "端口无效: {}": "Invalid port: {}",
    "私钥文件不存在: {}": "Private key not found: {}",
    "SSH 远程训练需要 paramiko，请执行: pip install paramiko": "SSH training requires Paramiko. Run: pip install paramiko",
    "SSH 认证失败（{}）：请检查用户名、密码或私钥": "SSH authentication failed ({}). Check the username, password or private key.",
    "无法连接 {}: {}": "Could not connect to {}: {}",
    "远端 Python 无法运行（命令: {}，退出码 {}）:": "Remote Python failed (command: {}, exit code {}):",
    "远端安装依赖失败（退出码 {}）": "Remote package installation failed (exit code {}).",
    "远端 Python（{}）未安装 PyTorch。请在服务器上安装与 CUDA 匹配的 torch，"
    "或在「远端 Python」中填写已装好 PyTorch 的解释器路径（如 /root/miniconda3/envs/xxx/bin/python）":
        "PyTorch is missing from {}. Install a CUDA-compatible build or set Remote Python to an interpreter with PyTorch.",
    "远端缺少训练依赖: {}。可勾选「自动安装缺少的依赖」，或在服务器上执行: {}":
        "Missing remote dependencies: {}. Enable “Install missing packages” or run on the server: {}",
    "无法创建远端目录 {}: {}": "Could not create remote folder {}: {}",
    "远端解压失败: {}": "Remote extraction failed: {}",
    "远端启动训练失败: {}": "Could not start remote training: {}",
    "远端训练进程意外退出，日志: {}": "Remote training exited unexpectedly. Log: {}",
    "SSH 连接中断（{}），远端训练仍在后台运行，产物目录: {}":
        "SSH disconnected ({}). Training is still running on the server. Output folder: {}",
    "远端训练失败（退出码 {}），日志: {}": "Remote training failed (exit code {}). Log: {}",
    "缺少 config_path": "Missing config_path.",
    "配置文件不存在: {}": "Configuration not found: {}",
    "数据目录不存在: {}": "Data folder not found: {}",
    "继续训练权重不存在: {}": "Checkpoint not found: {}",
    "数据集「{}」中没有可用于训练的已标注样本（预测/候选状态的样本默认不参与训练）":
        "No annotated samples in “{}”. Predicted and candidate samples are excluded by default.",
    "数据集中没有训练集或未划分的已标注样本（验证集、测试集样本不用于训练）":
        "No annotated training or unassigned samples. Validation and test samples are excluded.",
    "配对列表为空，没有可训练的样本": "No image and mask pairs available for training.",
    "多类别语义分割，背景 0，前景类别 {}": "Multiclass segmentation with background 0 and foreground classes {}",
    "请先将实例数据集转换为语义数据集再训练。": "Convert the instance dataset to semantic labels before training.",
    "继续训练的权重与当前数据集类别不匹配，请检查类别编号与名称。":
        "The checkpoint and dataset have different classes. Check the class IDs and names.",
    "数据目录按划分组织：训练 {}，验证 （无，将随机划出）": "Training folder: {}. Validation samples will be selected randomly.",
    "数据目录按划分组织：训练 {}，验证 {}": "Training folder: {}, validation folder: {}",
    "训练样本 {} 个，验证样本 {} 个": "Training samples: {}, validation samples: {}",
    "切块边长 {} 像素，本次训练和验证尺寸从 {}×{} 调整为 {}×{}。":
        "Tile size {} px. Training and validation input adjusted from {}×{} to {}×{} for this run.",
    "数据集「{}」没有可训练的切块，请检查前景比例阈值。":
        "No tiles available for training in “{}”. Check the foreground ratio threshold.",
    "DataLoader num_workers 已设为 0（单进程模式）": "DataLoader num_workers set to 0 (single process).",
    "训练集样本数 ({}) 小于 batch_size ({})，已自动将 batch_size 调整为 {}":
        "Fewer training samples ({}) than batch_size ({}). Reduced batch_size to {}.",
    "当前设备不支持 CUDA，已自动将 pin_memory 设为 False": "CUDA unavailable. Set pin_memory to False.",
    "使用 CPU 训练（已勾选仅使用 CPU）": "Training on CPU (CPU only selected).",
    "未检测到 CUDA，将使用 CPU 训练（速度较慢属正常）": "CUDA unavailable. Training on CPU may be slower.",
    "Error: DINOv3 模型需要 'transformers'。请安装: pip install transformers":
        "Error: DINOv3 requires transformers. Run: pip install transformers",
    "Error: 请在 model.checkpoint 填写官方 mobile_sam.pt 的路径（见 resources/configs/mobile_sam.yaml）":
        "Error: Set model.checkpoint to the official mobile_sam.pt path (see resources/configs/mobile_sam.yaml).",
    "没有可训练参数，请检查 freeze_encoder_stages": "No trainable parameters. Check freeze_encoder_stages.",
    "已冻结编码器阶段 {}（含 BN 运行统计，stem 仍可训练）：冻结 {}，可训练 {}":
        "Frozen encoder stages: {} (including BN statistics, stem trainable). Frozen: {}, trainable: {}",
    "从 checkpoint 继续训练: {}": "Resuming from checkpoint: {}",
    "以微调模式加载权重: {}": "Loading weights for fine-tuning: {}",
    "已重置轮次、优化器、学习率调度与最佳 Dice，从第 1 轮开始微调":
        "Reset epoch, optimizer, scheduler and best Dice; starting fine-tuning from epoch 1.",
    "加载时缺少的键（将随机初始化）: {} 个": "Missing keys (randomly initialized): {}",
    "加载时多余的键（已忽略）: {} 个": "Unexpected keys (ignored): {}",
    "恢复优化器/轮次失败，仅使用模型权重: {}": "Could not restore optimizer and epoch. Using model weights only: {}",
    "已恢复优化器、调度器与轮次，从 epoch {} 继续，当前 best_dice={}":
        "Restored optimizer, scheduler and epoch. Resuming at epoch {}, best_dice={}",
    "checkpoint 无优化器/轮次，仅加载模型参数，从第 1 轮开始":
        "Checkpoint has no optimizer or epoch. Loaded weights only, starting at epoch 1.",
    "旧 checkpoint 缺少 scheduler 状态，按已完成 {} 轮恢复至调度步 {}":
        "Checkpoint has no scheduler state. Restored from {} completed epochs to scheduler step {}.",
    "旧 checkpoint 缺少 scheduler 状态：保留学习率和最佳 Dice，Plateau 的等待轮次及冷却计数从 0 开始，无法精确恢复历史调度":
        "Checkpoint has no scheduler state. Kept learning rate and best Dice, reset Plateau patience and cooldown counters.",
    "警告: 继续训练路径不存在或不是文件，将从头训练: {}": "Warning: Checkpoint not found. Training from scratch: {}",
    "训练曲线已保存: {}": "Training curves saved to {}",
    "最终指标图已保存: {}": "Final metrics plot saved to {}",
    "训练日志已保存: {}": "Training log saved to {}",
    "训练可视化和日志已生成！": "Training plots and logs saved.",
    "可视化失败（非致命）：{}": "Could not generate plots (non-fatal): {}",
}

_RULES = [
    (re.compile("(.*?)".join(map(re.escape, src.split("{}")))), dst)
    for src, dst in _MESSAGES.items()
]
_PREFIX = re.compile(r"\s*(?:(?:INFO|WARNING|ERROR):root:)?(?:[\w.]+Error: )?")


def _split_summary(splits: str) -> str:
    """Translate the counts emitted by datasets.training_source.describe_splits."""
    unassigned = re.fullmatch(r"未划分 (\d+) 对，训练时按比例随机划出验证集", splits)
    if unassigned:
        return f"{unassigned[1]} unassigned pairs, using a random validation split"
    counts = re.fullmatch(
        r"训练集 (\d+)(?: \+ 未划分 (\d+))? 用于训练，"
        r"(?:验证集 (\d+) 用于验证|无验证集，从训练样本中按比例随机划出)"
        r"(?:，测试集 (\d+) 不参与训练)?", splits,
    )
    if not counts:
        return splits
    train, extra, val, test = counts.groups()
    parts = [f"Training: {train}" + (f" + {extra} unassigned" if extra else "")]
    parts.append(f"validation: {val}" if val else "random validation split")
    if test:
        parts.append(f"test: {test} (excluded)")
    return ", ".join(parts)


def _translate(message: str) -> str:
    env = re.fullmatch(r"远端环境: Python (.*?)，PyTorch (.*?)，(.*)", message)
    if env:
        python, torch, gpu = env.groups()
        if torch == "未安装":
            torch = "not installed"
        gpu = {"CUDA 可用": "CUDA available", "无可用 GPU（将使用 CPU）": "No GPU available (using CPU)"}.get(gpu, gpu)
        return f"Remote environment: Python {python}, PyTorch {torch}, {gpu}"

    dataset = re.fullmatch(r"从数据集索引读取已标注样本: (.*)；(.*)", message)
    if dataset:
        return f"Annotated samples from dataset index: {dataset[1]} · {_split_summary(dataset[2])}"

    for pattern, template in _RULES:
        match = pattern.fullmatch(message)
        if match:
            return template.format(*match.groups())
    return tr(message)


def training_log_text(text: str) -> str:
    if language() != "en" or text.isascii():
        return text
    lines = []
    for line in text.split("\n"):
        prefix = _PREFIX.match(line).group()
        lines.append(prefix + _translate(line[len(prefix):]))
    return "\n".join(lines)
