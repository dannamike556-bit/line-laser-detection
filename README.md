# 线激光图像检测

这是一个基于 OpenCV 的计算机视觉小项目，用于从图片中检测红色线激光区域，并输出二值 mask、检测叠加图和统计结果。项目重点展示图像预处理、HSV 颜色分割、自适应阈值、形态学处理和连通域筛选等图像处理流程。

## 项目效果

| 原始图片 | 检测结果 | Mask |
| --- | --- | --- |
| ![原始图片](images/001.jpg) | ![检测结果](output_detect/detect_001.jpg) | ![Mask](output_mask/mask_001.jpg) |

检测结果中，绿色区域表示算法识别出的线激光位置。

## 功能

- 批量读取 `images/` 文件夹中的图片
- 提取红色线激光区域并生成二值 mask
- 将检测区域叠加到原图上，方便人工检查
- 统计每张图的检测像素数、mask 占比、亮度和处理时间
- 自动生成 `result.csv` 和 `summary.txt`

## 项目结构

```text
laser_test_project/
├── main.py              # 核心检测程序
├── requirements.txt     # Python 依赖
├── images/              # 测试输入图片
├── output_detect/       # 检测叠加结果
├── output_mask/         # 二值 mask 输出
├── result.csv           # 每张图片的统计结果
└── summary.txt          # 本次测试汇总
```

## 运行方法

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

运行后会自动更新：

- `output_detect/`
- `output_mask/`
- `result.csv`
- `summary.txt`

## 当前测试结果

当前测试集共 14 张图片，14 张均检测到线激光区域。平均处理时间约为 31 ms/张，平均 mask 占比约为 0.015。

## AI 使用说明

本项目在开发过程中使用了 vibe coding 的方式进行迭代，AI agent 使用的是 Codex。早期版本主要依赖固定阈值进行红色激光识别，在不同亮度、不同背景的图片上容易出现漏检或误检。

在调试过程中，我通过观察输出结果、分析失败样例，并引导 Codex 一起改进检测逻辑：从单一固定阈值调整为结合图像亮度、红色通道优势值和候选像素分布的自适应阈值方法。同时加入中值滤波、形态学闭运算和连通域筛选，使算法对暗图、亮图和局部强反光情况更稳定。

AI 在本项目中主要用于辅助代码实现、解释图像处理思路和帮助迭代调参；核心目标、测试样例观察、效果判断和最终方案选择由我完成。

## 技术说明

核心逻辑在 `main.py` 的 `extract_laser_mask` 函数中：

- 先对图片做高斯模糊，减少噪声影响
- 转换到 HSV 色彩空间，筛选红色 hue 范围
- 结合红色通道优势值 `red_score` 和 `red_excess` 做候选区域判断
- 根据图像亮度和候选像素分布动态调整阈值
- 使用中值滤波和形态学闭运算优化 mask
- 使用连通域面积、长宽比和填充率过滤误检区域

这个项目没有训练深度学习模型，重点是用传统计算机视觉方法解决具体检测任务，适合作为图像处理与工程实现能力的展示作品。
