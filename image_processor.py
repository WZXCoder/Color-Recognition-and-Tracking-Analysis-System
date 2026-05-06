import cv2
import numpy as np
from collections import deque


def estimate_color_temperature(bgr_image):
    """
    根据图像估算相关色温（CCT）并判断冷暖色
    
    Args:
        bgr_image: BGR格式图像
        
    Returns:
        tuple: (色温值(K), 色温描述, 冷暖判断)
    """
    if bgr_image.size == 0:
        return (0, "无法计算", "未知")
    
    # 计算图像平均BGR值
    mean_bgr = cv2.mean(bgr_image)[:3]
    b, g, r = mean_bgr
    
    # 将BGR转换为RGB
    r, g, b = int(r), int(g), int(b)
    
    # 避免除零
    if r + g + b == 0:
        return (0, "无法计算", "未知")
    
    # 计算简单的色温估算值
    # 使用灰度世界假设和白平衡原理
    r_gray = r / (r + g + b)
    g_gray = g / (r + g + b)
    b_gray = b / (r + g + b)
    
    # 计算颜色比例
    # 冷色：蓝色成分高，暖色：红色成分高
    if b_gray > r_gray:
        # 偏冷色，色温较高
        ratio = b_gray / max(r_gray, 0.001)
        cct = 5000 + (ratio - 1) * 3000
    else:
        # 偏暖色，色温较低
        ratio = r_gray / max(b_gray, 0.001)
        cct = 5000 - (ratio - 1) * 2500
    
    # 限制色温范围
    cct = max(1000, min(15000, cct))
    
    # 判断冷暖色
    if cct < 3500:
        temp_type = "暖色"
        description = "暖色调光源"
    elif cct < 5500:
        temp_type = "中性"
        description = "中性色调光源"
    else:
        temp_type = "冷色"
        description = "冷色调光源"
    
    return (int(cct), description, temp_type)


def process_frame(frame, h_min, h_max, s_min, s_max, v_min, v_max,
                  roi_rect, trail_points, show_trail, max_trail_len=64):
    """
    对输入帧进行颜色识别、轮廓检测、轨迹更新，并返回处理后的帧与统计信息。
    参数:
        frame: BGR 图像
        h_min, h_max, s_min, s_max, v_min, v_max: HSV 阈值
        roi_rect: (x1, y1, x2, y2) 或 None
        trail_points: 已有的轨迹点 deque
        show_trail: 是否绘制轨迹
        max_trail_len: 轨迹最大长度
    返回:
        processed_frame, stats, region_desc, detected_blobs, current_hist, updated_trail_points
    """
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    lower_bound = np.array([h_min, s_min, v_min])
    upper_bound = np.array([h_max, s_max, v_max])

    if roi_rect is not None:
        x1, y1, x2, y2 = roi_rect
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(frame.shape[1], x2), min(frame.shape[0], y2)
        roi_hsv = hsv[y1:y2, x1:x2]
        roi_mask = cv2.inRange(roi_hsv, lower_bound, upper_bound)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        mask[y1:y2, x1:x2] = roi_mask
        h_channel = roi_hsv[:, :, 0].flatten()
        region_desc = "ROI"
    else:
        mask = cv2.inRange(hsv, lower_bound, upper_bound)
        h_channel = hsv[:, :, 0].flatten()
        region_desc = "全图"

    # 更新直方图
    if h_channel.size > 0:
        hist_h = cv2.calcHist([h_channel], [0], None, [18], [0, 180])
        current_hist = hist_h.flatten()
    else:
        current_hist = np.zeros(18)

    # S通道直方图 (256 bins for 0-255)
    if roi_rect is not None:
        s_channel = roi_hsv[:, :, 1].flatten()
        v_channel = roi_hsv[:, :, 2].flatten()
    else:
        s_channel = hsv[:, :, 1].flatten()
        v_channel = hsv[:, :, 2].flatten()

    if s_channel.size > 0:
        hist_s = cv2.calcHist([s_channel], [0], None, [18], [0, 256])
        current_hist_s = hist_s.flatten()
    else:
        current_hist_s = np.zeros(18)

    if v_channel.size > 0:
        hist_v = cv2.calcHist([v_channel], [0], None, [18], [0, 256])
        current_hist_v = hist_v.flatten()
    else:
        current_hist_v = np.zeros(18)

    # 形态学处理
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detected_blobs = []
    max_contour = None
    max_area = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 500:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            else:
                cx, cy = 0, 0
            x, y, w, h = cv2.boundingRect(cnt)
            detected_blobs.append({"center": (cx, cy), "area": int(area), "bbox": (x, y, w, h)})
            if area > max_area:
                max_area = area
                max_contour = {"center": (cx, cy), "bbox": (x, y, w, h)}

    # 更新轨迹
    updated_trail_points = deque(trail_points, maxlen=max_trail_len)
    if max_contour is not None:
        current_centroid = max_contour["center"]
        updated_trail_points.append(current_centroid)
    else:
        current_centroid = None

    # 绘图
    # 绘制色块矩形和面积
    for blob in detected_blobs:
        x, y, w, h = blob["bbox"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"A:{blob['area']}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # 绘制质心
    if current_centroid is not None:
        cv2.circle(frame, current_centroid, 8, (0, 0, 255), -1)
        cv2.circle(frame, current_centroid, 2, (255, 255, 255), -1)

    # 绘制轨迹
    if show_trail:
        for i in range(1, len(updated_trail_points)):
            if updated_trail_points[i - 1] is None or updated_trail_points[i] is None:
                continue
            cv2.line(frame, updated_trail_points[i - 1], updated_trail_points[i], (255, 0, 255), 2)

    cv2.putText(frame, "Tracking", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # 颜色统计
    if roi_rect is not None:
        x1, y1, x2, y2 = roi_rect
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(frame.shape[1], x2), min(frame.shape[0], y2)
        stats = color_statistics(frame[y1:y2, x1:x2], hsv[y1:y2, x1:x2])
    else:
        stats = color_statistics(frame, hsv)

    return frame, stats, region_desc, detected_blobs, current_hist, current_hist_s, current_hist_v, updated_trail_points


def color_statistics(bgr_image, hsv_image):
    """计算指定区域的颜色统计：主色调、平均RGB"""
    if bgr_image.size == 0:
        return "无有效区域"
    mean_val = cv2.mean(bgr_image)
    mean_rgb = (int(mean_val[2]), int(mean_val[1]), int(mean_val[0]))
    h_channel = hsv_image[:, :, 0].flatten()
    hist = cv2.calcHist([h_channel], [0], None, [18], [0, 180])
    dominant_bin = np.argmax(hist)
    dominant_hue = dominant_bin * 10 + 5
    hue_names = [
        (0, 15, "红"), (16, 30, "橙"), (31, 45, "黄"),
        (46, 75, "绿"), (76, 95, "青"), (96, 115, "蓝"),
        (116, 135, "紫"), (136, 160, "洋红"), (161, 179, "红")
    ]
    dominant_name = "未知"
    for low, high, name in hue_names:
        if low <= dominant_hue <= high:
            dominant_name = name
            break
    percentage = (hist[dominant_bin][0] / h_channel.size) * 100
    return f"主色调: {dominant_name} ({percentage:.1f}%)\n平均RGB: {mean_rgb}"


def calculate_hue_distribution(hsv_image):
    """计算各色调在图像中的占比分布
    
    Args:
        hsv_image: HSV格式图像
        
    Returns:
        dict: 各色调占比，格式如 {'红': 30.0, '橙': 20.0, ...}
    """
    if hsv_image.size == 0:
        return {}
    
    h_channel = hsv_image[:, :, 0].flatten()
    total_pixels = h_channel.size
    
    # 定义色调区间
    hue_intervals = [
        (0, 15, "红"),
        (16, 30, "橙"),
        (31, 45, "黄"),
        (46, 75, "绿"),
        (76, 95, "青"),
        (96, 115, "蓝"),
        (116, 135, "紫"),
        (136, 160, "洋红"),
        (161, 179, "红")  # 红色区间结束
    ]
    
    distribution = {}
    
    for low, high, name in hue_intervals:
        # 计算在该区间内的像素数
        mask = (h_channel >= low) & (h_channel <= high)
        count = np.sum(mask)
        percentage = (count / total_pixels) * 100
        
        if name in distribution:
            distribution[name] += percentage
        else:
            distribution[name] = percentage
    
    # 按占比从高到低排序
    distribution = dict(sorted(distribution.items(), key=lambda x: x[1], reverse=True))
    
    return distribution
