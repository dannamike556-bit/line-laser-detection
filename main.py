import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def extract_laser_mask(img):
   
    height, width = img.shape[:2]

    blur = cv2.GaussianBlur(img, (3, 3), 0) #模糊图像以减少噪声，可能会有一些噪点被认为是红色激光
    blue, green, red = cv2.split(blur) #将模糊后的图像分成蓝色、绿色和红色通道，这样红色值很高就被判定为红色激光，opnecv的颜色通道顺序是BGR
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV) #将模糊后的图像从BGR颜色空间转换到HSV颜色空间，HSV颜色空间更适合进行颜色分割
    hue, sat, val = cv2.split(hsv) #将HSV图像分成色调、饱和度和值三个通道，这样可以根据色调和饱和度来判断哪些像素可能是红色激光
    # 其中hue表示颜色的类型，saturation表示颜色的纯度，value表示颜色的亮度。红色激光通常具有特定的色调范围和较高的饱和度，因此可以通过这些通道来提取红色激光区域。
    red16 = red.astype(np.int16)
    green16 = green.astype(np.int16)
    blue16 = blue.astype(np.int16) #unint8类型的像素值范围是0-255，转换为int16可以避免在计算红色得分时出现溢出问题，因为红色得分可能会超过255。

    red_score = red16 - np.maximum(green16, blue16)#如果红色像素值-max（绿色、蓝色）仍是一个较大的整数，则被认定为红色
    red_excess = 2 * red16 - green16 - blue16 #红色比绿+蓝整体高多少
    mean_gray = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) #计算平均灰度值，因为我的图片有亮图和暗图，两种图对应不同的判断阈值

    
    min_sat = 28 if mean_gray < 30 else 40#饱和度
    min_val = 8 if mean_gray < 30 else 20#亮度

    hue_mask = (hue <= 12) | (hue >= 168) #红色在HSV颜色空间中通常位于色调的两端，分别是0-12度和168-180度，因此通过这个条件来创建一个布尔掩码，标记出可能是红色的像素位置
    candidate = (
        hue_mask
        & (sat >= min_sat)
        & (val >= min_val)
        & (red_score >= 6)
        & (red_excess >= 12)
    )#返回一个布尔值，红光返回true，非红光返回false，但这里6和12都是经验阈值

    if not np.any(candidate):
        return np.zeros((height, width), dtype=np.uint8)

    valid_scores = red_score[candidate]
    max_score = float(valid_scores.max())
    p90 = float(np.percentile(valid_scores, 90))
    p98 = float(np.percentile(valid_scores, 98))#计算红色得分的最大值、90百分位数和98百分位数，这些统计信息将用于动态调整红色得分的阈值，以适应不同图像的亮度和对比度情况。
    
    if int(candidate.sum()) > 0.12 * height * width:
        score_thr = max(12, min(100, max(0.35 * max_score, 0.75 * p98)))
    else:
        score_thr = max(10, min(90, max(0.30 * max_score, 0.75 * p90)))

    mask = (candidate & (red_score >= score_thr)).astype(np.uint8) * 255#做初筛，保留条件（可能是红色+红色强度足够高）
    mask = cv2.medianBlur(mask, 3)#做中值滤波，去掉一些小噪声，看每个像素周围 3x3 的小区域，取里面最常见/中间的值来替换当前像素。这样零散噪声会被抹掉，而主要的激光形状会保留下来。

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)#做形态学闭运算，主要作用是：连接断开的激光区域、填补很小的黑洞/缝隙。

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)##分析mask里的白色区域，把互相连在一起的白色像素块分成不同的连通块，并计算每个连通块的统计信息，包括边界框和面积。这样我们就可以根据这些统计信息来判断哪些连通块可能是真正的激光区域，哪些可能是噪声。
    clean_mask = np.zeros_like(mask)#保留有激光区域
    image_area = height * width#计算总像素数。后面会用它来判断某个连通块面积是不是太小或太大。

    for i in range(1, num_labels):
        x, y, component_width, component_height, area = stats[i]

        if area < max(8, image_area * 0.000015):#如果连通块的面积小于8像素或者小于总像素数的0.0015%，就认为它是噪声，忽略掉，
            continue

        long_side = max(component_width, component_height)
        short_side = max(1, min(component_width, component_height))
        elongation = long_side / short_side
        fill_ratio = area / float(component_width * component_height)#计算连通块外接矩形的面积，然后计算白色像素的面积，看是否占矩形面积的较大部分

        keep_line = (#如果连通块的长度是否足够长
            long_side >= max(18, 0.03 * max(height, width))
            and elongation >= 1.6
        )
        keep_large_laser = (#面积足够大
            area >= max(80, image_area * 0.00035)
            and long_side >= max(25, 0.04 * max(height, width))
        )
        keep_bright_spot = (#亮度足够量
            area >= max(35, image_area * 0.00008)
            and max_score >= 60
            and fill_ratio >= 0.05
        )

        if keep_line or keep_large_laser or keep_bright_spot:
            clean_mask[labels == i] = 255 #这是为了兼容不同情况：激光可能是一条线，也可能是一小段亮斑，也可能是一块较粗的红色区域

    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return clean_mask #再做一次闭运算，因为前面筛选后可能会有一些小的缝隙，闭运算可以把这些缝隙填补起来，让激光区域更完整。


def enhance_dark_image_for_display(img):#增强现实，不是必须，只影响标记图的显示效果，主要是为了让那些非常暗的图像中的绿色标记更容易被看到。对于亮度较高的图像，这个函数不会做任何改变。

    """Mildly brighten very dark outputs so the green mark is easier to inspect."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_gray = float(np.mean(gray))

    if mean_gray >= 60:
        return img.copy()

    gamma = 0.65 if mean_gray < 20 else 0.80
    lookup = np.array(
        [((value / 255.0) ** gamma) * 255 for value in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(img, lookup)


image_dir = Path("images")#设置输出文件夹

output_dir = Path("output_detect")
output_dir.mkdir(exist_ok=True)

mask_dir = Path("output_mask")
mask_dir.mkdir(exist_ok=True)

image_paths = []
for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
    image_paths.extend(image_dir.glob(ext))
image_paths = sorted(image_paths)

print(f"一共找到 {len(image_paths)} 张图片")

results = [] #创建空列表来存储每张图片的检测结果，后面会把这个列表转换成DataFrame并保存为CSV文件。每个元素都是一个字典，包含了图片名称、尺寸、激光像素数量、mask占比、检测状态、灰度统计信息和处理时间等信息。这样我们就可以很方便地分析和总结检测结果了。

for img_path in tqdm(image_paths):#读取图片，显示进度，返回是否读取成功
    start_time = time.time()

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"读取失败：{img_path.name}")
        continue

    height, width = img.shape[:2]
    mask = extract_laser_mask(img)
    laser_pixel_count = int(np.count_nonzero(mask))
    mask_path = mask_dir / f"mask_{img_path.name}"
    cv2.imwrite(str(mask_path), mask)#生成output_mask里的图片

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    max_gray = int(np.max(gray))
    mean_gray = float(np.mean(gray))

    result_img = enhance_dark_image_for_display(img)
    result_img[mask > 0] = [0, 255, 0]#在结果图上把mask里白色的像素位置标记成绿色，这是在把红色检测图转化为普通灰度图，在普通灰度图上直接标绿色，不在红色检测图上标是因为可以对照原图看那些地方被正确识别了

    output_path = output_dir / f"detect_{img_path.name}"
    cv2.imwrite(str(output_path), result_img)

    process_time_ms = (time.time() - start_time) * 1000
    mask_ratio = laser_pixel_count / (width * height)#这段就是保存检测叠加图，同时记录这张图处理用了多久、检测出的激光区域占多大比例。
    
    if laser_pixel_count > 0:
        detect_status = "detected"
    else:
        detect_status = "not_detected" #如果检测到激光像素数量大于0，就认为检测成功，否则认为没有检测到。这是一个比较简单的判断标准，可能会有误判，但对于这个任务来说应该是足够的。
    results.append(
    {
        "image_name": img_path.name,
        "width": width,
        "height": height,
        "laser_pixel_count": laser_pixel_count,
        "mask_ratio": round(mask_ratio, 6),
        "detect_status": detect_status,
        "max_gray": max_gray,
        "mean_gray": round(mean_gray, 2),
        "process_time_ms": round(process_time_ms, 2),
    }#保存在result中
)

df = pd.DataFrame(results)

df.to_csv("result.csv", index=False, encoding="utf-8-sig")
summary_path = Path("summary.txt")#存为csv

total_images = len(df)
detected_images = (df["detect_status"] == "detected").sum()
avg_time = df["process_time_ms"].mean()
avg_mask_ratio = df["mask_ratio"].mean()#存表

with open(summary_path, "w", encoding="utf-8") as f:
    f.write("线激光图像检测测试总结\n")
    f.write("====================\n")
    f.write(f"测试图片数量：{total_images}\n")
    f.write(f"成功检测数量：{detected_images}\n")
    f.write(f"未检测数量：{total_images - detected_images}\n")
    f.write(f"平均处理时间：{avg_time:.2f} ms\n")
    f.write(f"平均 mask 占比：{avg_mask_ratio:.6f}\n")


print("测试总结已保存到 summary.txt。")

print("处理完成。")
print("检测结果图片已保存到 output_detect 文件夹。")
print("统计结果已保存到 result.csv。")
