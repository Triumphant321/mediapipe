# MediaPipe + D435i + 1D-CNN 实时动作识别

本项目用于：
- 使用 `MediaPipe` 提取人体上半身关键点
- 融合 `D435i` 深度信息
- 训练 `1D-CNN` 动作分类器
- 在实时视频左上角显示动作类别与置信度

## 数据目录约定

训练数据支持两类来源：

1. 普通视频（RGB）
- `data/video/<label>/*.mp4`

2. 深度数据（D435i 采集）
- `data/deepvideo/deepdata*/<label>/clip_xxxxx/`
- 每个 `clip_xxxxx` 内包含：
`color.mp4`、`depth.npz`、`meta.json`

## 目标分类

默认四分类：
- `empty`（由 `idle` 自动映射）
- `left_handshake`
- `right_handshake`
- `wave`

说明：
- 如果数据中存在 `clap`，可通过参数映射到 `wave`。

## 环境安装

建议在 conda 环境中执行：

```bash
pip install mediapipe==0.10.14 opencv-python numpy torch pyrealsense2
```

## 一键训练并实时识别（D435i）

```bash
python action_1dcnn_realtime.py --seq-len 20 --max-samples-per-class 300 --epochs 18
```

运行逻辑：
- 先提取特征并训练模型
- 模型保存到 `artifacts/action_1dcnn.pt`
- 训练结束后自动打开 D435i 实时识别窗口
- 按 `q` 退出

## 常用命令

仅训练，不开实时窗口：

```bash
python action_1dcnn_realtime.py --skip-realtime
```

仅实时识别（使用已训练模型）：

```bash
python action_1dcnn_realtime.py --skip-train
```

强制重建特征缓存：

```bash
python action_1dcnn_realtime.py --rebuild-cache
```

将 `clap` 数据并入 `wave`：

```bash
python action_1dcnn_realtime.py --map-clap-to-wave
```

## 输出文件说明

- 模型文件：`artifacts/action_1dcnn.pt`
- 特征缓存：`artifacts/features_cache.npz`

## 常见提示说明

运行时可能看到以下警告：
- `inference_feedback_manager...`
- `protobuf ... deprecated`

这些通常是第三方库提示，不是训练失败。只要没有 `Traceback`，且出现了模型保存日志，即可认为流程正常。
