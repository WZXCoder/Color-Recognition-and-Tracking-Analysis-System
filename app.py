import cv2
import numpy as np
from collections import deque
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
import datetime
import csv
import colorsys

from constants import COLOR_PRESETS
from image_processor import process_frame, color_statistics, calculate_hue_distribution, estimate_color_temperature
from gui import build_gui, draw_histogram, draw_pie_chart


class ColorTrackerApp:
    def __init__(self, window):
        self.window = window
        self.window.title("色谱追踪分析系统")
        self.window.geometry("1200x700")
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.cap = None
        self.mode = None
        self.static_frame = None
        self.trail_points = deque(maxlen=64)
        self.current_color = 'red'
        self.roi_rect = None
        self.roi_selecting = False
        self.start_x = self.start_y = 0
        self.scale_factor = 1.0
        self.temp_roi_id = None

        # 播放控制
        self.is_paused = False
        self.video_total_frames = 0
        self.video_current_frame = 0
        self.progress_var = tk.DoubleVar()
        self.progress_update_flag = True
        self.playback_speed = 1.0
        self.frame_skip_counter = 0.0

        # 录制相关
        self.video_writer = None
        self.is_recording = False
        self.last_processed_frame = None
        self.recording_roi = None

        # 摄像头源
        self.camera_indices = []
        self.selected_camera_index = tk.IntVar(value=0)

        # 直方图数据
        self.current_hist_h = np.zeros(18)
        self.current_hist_s = np.zeros(18)
        self.current_hist_v = np.zeros(18)

        # 鼠标拾色
        self.current_raw_frame = None
        self.x_offset = self.y_offset = 0
        self.picker_mode = tk.BooleanVar(value=False)

        # 操作日志
        self.operation_logs = []

        # 构建界面
        build_gui(self)
        self.scan_cameras()

        # 事件绑定
        self.canvas.bind("<ButtonPress-1>", self.on_roi_press)
        self.canvas.bind("<B1-Motion>", self.on_roi_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_roi_release)
        self.canvas.bind("<Motion>", self.on_mouse_motion)

        # 启动帧更新
        self.update_frame()

    def _canvas_to_image_coords(self, disp_x, disp_y):
        """将画布坐标映射回原图坐标。"""
        if self.scale_factor <= 0:
            return None, None
        return (
            int((disp_x - self.x_offset) / self.scale_factor),
            int((disp_y - self.y_offset) / self.scale_factor)
        )

    def _write_image_file(self, file_path, image):
        """兼容 Windows 路径的图片写入，失败时返回 False。"""
        ext = os.path.splitext(file_path)[1]
        if not ext:
            ext = ".png"
        success, encoded = cv2.imencode(ext, image)
        if not success:
            return False
        try:
            encoded.tofile(file_path)
            return True
        except Exception:
            return False

    def _read_next_video_frame(self):
        """读取下一帧视频，并同步帧号。"""
        if not self.cap or not self.cap.isOpened():
            return False, None
        ret, frame = self.cap.read()
        if ret:
            self.video_current_frame = max(0, int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        return ret, frame

    # ---------- 操作日志 ----------
    def log_operation(self, operation_type, details):
        """记录操作日志"""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = {
            'timestamp': timestamp,
            'type': operation_type,
            'details': details
        }
        self.operation_logs.append(log_entry)
        
        # 更新日志显示
        if hasattr(self, 'log_listbox'):
            log_text = f"[{timestamp}] {operation_type}: {details}"
            self.log_listbox.insert(tk.END, log_text)
            # 自动滚动到底部
            self.log_listbox.see(tk.END)

    def export_logs(self):
        """导出日志为TXT文件"""
        if not self.operation_logs:
            messagebox.showwarning("提示", "暂无操作日志")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("TXT文件", "*.txt"), ("所有文件", "*.*")],
            title="导出操作日志"
        )
        if not file_path:
            return
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write("           色谱追踪分析系统 - 操作日志\n")
                f.write("=" * 60 + "\n\n")
                
                for log in self.operation_logs:
                    f.write(f"【{log['timestamp']}】\n")
                    f.write(f"  类型: {log['type']}\n")
                    f.write(f"  详情: {log['details']}\n")
                    f.write("-" * 40 + "\n")
            
            messagebox.showinfo("成功", f"日志已导出至：{file_path}")
        except Exception as e:
            messagebox.showerror("错误", f"导出失败：{str(e)}")

    # ---------- 摄像头扫描 ----------
    def scan_cameras(self):
        self.camera_indices.clear()
        for idx in range(10):
            cap_test = cv2.VideoCapture(idx)
            if cap_test.isOpened():
                self.camera_indices.append(idx)
            cap_test.release()
        if not self.camera_indices:
            self.camera_indices = [0]
        self.camera_combo['values'] = self.camera_indices
        if self.selected_camera_index.get() not in self.camera_indices:
            self.selected_camera_index.set(self.camera_indices[0])

    # ---------- 颜色预设与 HSV 设置 ----------
    def on_color_preset(self):
        color = self.color_var.get()
        self.current_color = color
        self._set_hsv_from_preset(color)
        self.trail_points.clear()
        self.log_operation("颜色预设", f"选择: {color}")

    def _set_hsv_from_preset(self, color_name):
        lower, upper = COLOR_PRESETS[color_name]
        self.h_min.set(lower[0]); self.h_max.set(upper[0])
        self.s_min.set(lower[1]); self.s_max.set(upper[1])
        self.v_min.set(lower[2]); self.v_max.set(upper[2])

    # ---------- 资源释放 ----------
    def release_cap(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        self.mode = None
        self.static_frame = None
        self.is_paused = False
        self.video_total_frames = 0
        self.video_current_frame = 0
        self.frame_skip_counter = 0.0
        self.progress_var.set(0)
        self.progress_label.config(text="00:00 / 00:00")
        self.is_recording = False
        self.recording_roi = None
        self.record_btn.config(text="开始录制视频")
        self.play_btn.config(state=tk.NORMAL)
        self.progress_bar.config(state=tk.NORMAL)
        self.current_raw_frame = None
        self.current_hist_h = np.zeros(18)
        self.current_hist_s = np.zeros(18)
        self.current_hist_v = np.zeros(18)
        draw_histogram(self.hist_canvas, self.current_hist_h, self.current_hist_s, self.current_hist_v, self.hist_channel_var.get())

    # ---------- 打开输入源 ----------
    def open_camera(self):
        self.release_cap()
        cam_idx = self.selected_camera_index.get()
        self.cap = cv2.VideoCapture(cam_idx)
        if not self.cap.isOpened():
            messagebox.showerror("错误", f"无法打开摄像头 (索引 {cam_idx})")
            return
        self.mode = 'camera'
        self.roi_rect = None
        self.roi_status_label.config(text="未选择 ROI", fg="red")
        self.trail_points.clear()
        self.play_btn.config(text="暂停")
        self.is_paused = False
        self.play_btn.config(state=tk.NORMAL)
        self.progress_bar.config(state=tk.NORMAL)
        self.log_operation("打开摄像头", f"摄像头索引: {cam_idx}")

    def open_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv")])
        if not file_path:
            return
        if not os.path.exists(file_path):
            messagebox.showerror("错误", f"文件不存在：{file_path}")
            return
        self.release_cap()
        self.cap = cv2.VideoCapture(file_path)
        if not self.cap.isOpened():
            messagebox.showerror("错误", "无法打开视频文件")
            return
        self.mode = 'video'
        self.roi_rect = None
        self.roi_status_label.config(text="未选择 ROI", fg="red")
        self.trail_points.clear()
        self.video_total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_current_frame = 0
        self.frame_skip_counter = 0.0
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.video_duration = self.video_total_frames / fps if fps > 0 else 0
        self.progress_bar.config(to=100)
        self.update_progress_display()
        self.play_btn.config(text="暂停")
        self.is_paused = False
        self.play_btn.config(state=tk.NORMAL)
        self.progress_bar.config(state=tk.NORMAL)
        self.log_operation("打开视频", f"路径: {file_path}")

    def open_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp")])
        if not file_path:
            return
        self.release_cap()
        try:
            with open(file_path, 'rb') as f:
                file_bytes = np.frombuffer(f.read(), np.uint8)
            self.static_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        except Exception as e:
            messagebox.showerror("错误", f"读取文件失败：{str(e)}")
            return
        if self.static_frame is None:
            messagebox.showerror("错误", "无法解码图片")
            return
        self.mode = 'image'
        self.roi_rect = None
        self.roi_status_label.config(text="未选择 ROI", fg="red")
        self.trail_points.clear()
        self.play_btn.config(state=tk.DISABLED)
        self.progress_bar.config(state=tk.DISABLED)
        self.log_operation("打开图片", f"路径: {file_path}")

    # ---------- ROI 交互 ----------
    def on_roi_press(self, event):
        if self.mode is None:
            return
        if self.picker_mode.get():
            self.pick_color_at_point(event.x, event.y)
            return
        self.roi_selecting = True
        self.start_x = event.x
        self.start_y = event.y
        if self.temp_roi_id:
            self.canvas.delete(self.temp_roi_id)
            self.temp_roi_id = None

    def on_roi_move(self, event):
        if not self.roi_selecting:
            return
        if self.temp_roi_id:
            self.canvas.delete(self.temp_roi_id)
        self.temp_roi_id = self.canvas.create_rectangle(
            self.start_x, self.start_y, event.x, event.y, outline='yellow', width=2
        )

    def on_roi_release(self, event):
        if not self.roi_selecting:
            return
        self.roi_selecting = False
        if self.temp_roi_id:
            self.canvas.delete(self.temp_roi_id)
            self.temp_roi_id = None
        x1, y1 = min(self.start_x, event.x), min(self.start_y, event.y)
        x2, y2 = max(self.start_x, event.x), max(self.start_y, event.y)
        if x2 - x1 < 10 or y2 - y1 < 10:
            self.roi_rect = None
            self.roi_status_label.config(text="ROI 过小，已忽略", fg="red")
            return
        x1_orig, y1_orig = self._canvas_to_image_coords(x1, y1)
        x2_orig, y2_orig = self._canvas_to_image_coords(x2, y2)
        if None in (x1_orig, y1_orig, x2_orig, y2_orig):
            self.roi_rect = None
            self.roi_status_label.config(text="ROI 选择失败", fg="red")
            return
        if self.current_raw_frame is not None:
            img_h, img_w = self.current_raw_frame.shape[:2]
            x1_orig = max(0, min(x1_orig, img_w))
            x2_orig = max(0, min(x2_orig, img_w))
            y1_orig = max(0, min(y1_orig, img_h))
            y2_orig = max(0, min(y2_orig, img_h))
        if x2_orig - x1_orig < 2 or y2_orig - y1_orig < 2:
            self.roi_rect = None
            self.roi_status_label.config(text="ROI 超出图像范围，已忽略", fg="red")
            return
        self.roi_rect = (x1_orig, y1_orig, x2_orig, y2_orig)
        self.roi_status_label.config(text=f"ROI: {self.roi_rect}", fg="green")
        self.log_operation("选择ROI区域", f"坐标: {self.roi_rect}")

    def clear_roi(self):
        self.roi_rect = None
        self.roi_status_label.config(text="未选择 ROI", fg="red")
        self.log_operation("清除ROI", "已清除ROI区域")

    def clear_trail(self):
        self.trail_points.clear()
        self.log_operation("清除轨迹", "已清除追踪轨迹")

    # ---------- 吸管取色 ----------
    def pick_color_at_point(self, disp_x, disp_y):
        if self.current_raw_frame is None:
            messagebox.showwarning("提示", "暂无图像数据")
            return
        img_h, img_w = self.current_raw_frame.shape[:2]
        orig_x, orig_y = self._canvas_to_image_coords(disp_x, disp_y)
        if 0 <= orig_x < img_w and 0 <= orig_y < img_h:
            bgr_pixel = self.current_raw_frame[orig_y, orig_x]
            hsv_pixel = cv2.cvtColor(np.uint8([[bgr_pixel]]), cv2.COLOR_BGR2HSV)[0][0]
            h, s, v = hsv_pixel
            h_min = max(0, h - 10); h_max = min(179, h + 10)
            s_min = max(0, s - 40); s_max = min(255, s + 40)
            v_min = max(0, v - 40); v_max = min(255, v + 40)
            self.h_min.set(h_min); self.h_max.set(h_max)
            self.s_min.set(s_min); self.s_max.set(s_max)
            self.v_min.set(v_min); self.v_max.set(v_max)
            self.trail_points.clear()
            messagebox.showinfo("取色成功",
                                f"以点击点HSV({h}, {s}, {v})为中心生成范围：\n"
                                f"H: {h_min}~{h_max}\nS: {s_min}~{s_max}\nV: {v_min}~{v_max}")
        else:
            messagebox.showwarning("提示", "点击位置超出图像范围")

    # ---------- 播放控制 ----------
    def toggle_play(self):
        if self.mode not in ['video', 'camera']:
            messagebox.showwarning("提示", "请先打开视频或摄像头")
            return
        self.is_paused = not self.is_paused
        self.play_btn.config(text="继续" if self.is_paused else "暂停")
        self.log_operation("播放控制", "暂停" if self.is_paused else "继续")

    def step_forward(self):
        if self.mode != 'video':
            messagebox.showwarning("提示", "仅视频支持逐帧前进")
            return
        if not self.is_paused:
            self.is_paused = True
            self.play_btn.config(text="继续")
        if self.cap and self.cap.isOpened() and self.video_current_frame < self.video_total_frames - 1:
            target_frame = self.video_current_frame + 1
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ret, frame = self.cap.read()
            if ret:
                self.video_current_frame = target_frame
                self.current_raw_frame = frame.copy()
                self.process_and_display_frame(frame)
                self.update_progress_display()
                self.log_operation("播放控制", f"逐帧前进到第 {self.video_current_frame} 帧")

    def set_playback_speed(self, speed):
        self.playback_speed = speed
        self.log_operation("播放速度", f"设置为: {speed}x")

    def update_progress_display(self):
        if self.mode != 'video' or self.video_total_frames == 0:
            return
        progress = (self.video_current_frame / self.video_total_frames) * 100
        self.progress_update_flag = False
        self.progress_var.set(progress)
        self.progress_update_flag = True
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap else 0
        current_seconds = self.video_current_frame / fps if fps > 0 else 0
        total_seconds = self.video_duration if hasattr(self, 'video_duration') else 0
        self.progress_label.config(
            text=f"{int(current_seconds // 60):02d}:{int(current_seconds % 60):02d} / "
                 f"{int(total_seconds // 60):02d}:{int(total_seconds % 60):02d}"
        )

    def on_progress_change(self, value):
        if not self.progress_update_flag or self.mode != 'video' or self.video_total_frames == 0:
            return
        target_frame = int((float(value) / 100) * self.video_total_frames)
        target_frame = max(0, min(target_frame, self.video_total_frames - 1))
        if self.cap and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            self.video_current_frame = target_frame
            ret, frame = self.cap.read()
            if ret:
                self.current_raw_frame = frame.copy()
                self.process_and_display_frame(frame)
                self.update_progress_display()

    # ---------- 录制与保存 ----------
    def save_current_frame(self):
        if self.last_processed_frame is None:
            messagebox.showwarning("提示", "暂无可保存的画面")
            return
        file_path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPG图片", "*.jpg"), ("PNG图片", "*.png"), ("BMP图片", "*.bmp")],
            title="保存当前帧"
        )
        if not file_path:
            return
        if self.roi_rect is not None:
            x1, y1, x2, y2 = self.roi_rect
            h, w = self.last_processed_frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            save_img = self.last_processed_frame[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else self.last_processed_frame
            roi_info = f" (ROI: {self.roi_rect})"
        else:
            save_img = self.last_processed_frame
            roi_info = ""
        try:
            if not self._write_image_file(file_path, save_img):
                raise OSError("图像编码或写入失败")
            messagebox.showinfo("成功", f"图片已保存至：{file_path}")
            self.log_operation("保存截图", f"路径: {file_path}{roi_info}")
        except Exception as e:
            messagebox.showerror("错误", f"保存失败：{str(e)}")

    def export_hist_image(self):
        channel = self.hist_channel_var.get()
        hist_h = self.current_hist_h if hasattr(self, 'current_hist_h') else np.zeros(18)
        hist_s = self.current_hist_s if hasattr(self, 'current_hist_s') else np.zeros(18)
        hist_v = self.current_hist_v if hasattr(self, 'current_hist_v') else np.zeros(18)

        canvas_w, canvas_h = 280, 150
        margin_left, margin_right = 30, 10
        margin_top, margin_bottom = 10, 20
        bar_area_w = canvas_w - margin_left - margin_right
        bar_area_h = canvas_h - margin_top - margin_bottom
        bin_count = 18
        bar_width = bar_area_w / bin_count

        img = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255

        if channel == 'H':
            max_val = np.max(hist_h) if np.max(hist_h) > 0 else 1
            for i, val in enumerate(hist_h):
                x0 = int(margin_left + i * bar_width)
                x1 = int(x0 + bar_width - 1)
                height = int((val / max_val) * bar_area_h)
                y1 = canvas_h - margin_bottom
                y0 = y1 - height
                hue_angle = i * 10 + 5
                h_norm = hue_angle / 179.0
                r, g, b = colorsys.hsv_to_rgb(h_norm, 1.0, 1.0)
                cv2.rectangle(img, (x0, y0), (x1, y1), (int(b * 255), int(g * 255), int(r * 255)), -1)
        elif channel == 'S':
            max_val = np.max(hist_s) if np.max(hist_s) > 0 else 1
            for i, val in enumerate(hist_s):
                x0 = int(margin_left + i * bar_width)
                x1 = int(x0 + bar_width - 1)
                height = int((val / max_val) * bar_area_h)
                y1 = canvas_h - margin_bottom
                y0 = y1 - height
                sat = i / 17.0
                cv2.rectangle(img, (x0, y0), (x1, y1), (int(sat * 128), int(sat * 128), int(sat * 255)), -1)
        elif channel == 'V':
            max_val = np.max(hist_v) if np.max(hist_v) > 0 else 1
            for i, val in enumerate(hist_v):
                x0 = int(margin_left + i * bar_width)
                x1 = int(x0 + bar_width - 1)
                height = int((val / max_val) * bar_area_h)
                y1 = canvas_h - margin_bottom
                y0 = y1 - height
                gray = int((i / 17.0) * 255)
                cv2.rectangle(img, (x0, y0), (x1, y1), (gray, gray, gray), -1)
        elif channel == 'Overlay':
            max_h = np.max(hist_h) if np.max(hist_h) > 0 else 1
            max_s = np.max(hist_s) if np.max(hist_s) > 0 else 1
            max_v = np.max(hist_v) if np.max(hist_v) > 0 else 1
            max_val = max(max_h, max_s, max_v)

            for i in range(bin_count):
                x0 = int(margin_left + i * bar_width)
                x1 = int(x0 + bar_width - 1)

                h_height = int((hist_h[i] / max_val) * bar_area_h * 0.45)
                s_height = int((hist_s[i] / max_val) * bar_area_h * 0.45)
                v_height = int((hist_v[i] / max_val) * bar_area_h * 0.45)

                base_y = canvas_h - margin_bottom

                v_y0 = base_y - v_height
                cv2.rectangle(img, (x0, v_y0), (x1, base_y), (128, 128, 128), -1)

                s_y0 = v_y0 - s_height
                cv2.rectangle(img, (x0, s_y0), (x1, v_y0), (102, 102, 255), -1)

                h_y0 = s_y0 - h_height
                cv2.rectangle(img, (x0, h_y0), (x1, s_y0), (255, 102, 102), -1)

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG图片", "*.png"), ("JPG图片", "*.jpg"), ("BMP图片", "*.bmp")],
            title="导出直方图图片"
        )
        if not file_path:
            return
        try:
            if not self._write_image_file(file_path, img):
                raise OSError("图像编码或写入失败")
            messagebox.showinfo("成功", f"直方图已导出至：{file_path}")
            self.log_operation("导出直方图图片", f"路径: {file_path}")
        except Exception as e:
            messagebox.showerror("错误", f"导出失败：{str(e)}")

    def export_hist_csv(self):
        hist_h = self.current_hist_h if hasattr(self, 'current_hist_h') else np.zeros(18)
        hist_s = self.current_hist_s if hasattr(self, 'current_hist_s') else np.zeros(18)
        hist_v = self.current_hist_v if hasattr(self, 'current_hist_v') else np.zeros(18)

        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV文件", "*.csv")],
            title="导出直方图数据"
        )
        if not file_path:
            return
        try:
            with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(['Bin', 'H', 'S', 'V'])
                for i in range(18):
                    writer.writerow([i, int(hist_h[i]), int(hist_s[i]), int(hist_v[i])])
                writer.writerow([])
                writer.writerow(['Total', int(np.sum(hist_h)), int(np.sum(hist_s)), int(np.sum(hist_v))])
            messagebox.showinfo("成功", f"直方图数据已导出至：{file_path}")
            self.log_operation("导出直方图CSV", f"路径: {file_path}")
        except Exception as e:
            messagebox.showerror("错误", f"导出失败：{str(e)}")

    def export_pie_image(self):
        hue_dist = self.current_hue_dist if hasattr(self, 'current_hue_dist') else {}
        
        canvas_w, canvas_h = 280, 180
        
        hue_colors = {
            "红": (68, 68, 255),
            "橙": (0, 136, 255),
            "黄": (0, 204, 255),
            "绿": (68, 255, 68),
            "青": (68, 255, 255),
            "蓝": (255, 68, 68),
            "紫": (255, 68, 170),
            "洋红": (170, 68, 255)
        }
        
        img = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
        
        center_x = canvas_w // 2
        center_y = 70
        radius = 60
        
        if not hue_dist:
            cv2.putText(img, "无数据", (center_x - 30, center_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
        else:
            start_angle = 0
            for hue_name, percentage in hue_dist.items():
                if percentage < 0.1:
                    continue
                
                color = hue_colors.get(hue_name, (136, 136, 136))
                extent = percentage * 3.6
                
                start_rad = (start_angle - 90) * (np.pi / 180)
                end_rad = ((start_angle + extent) - 90) * (np.pi / 180)
                
                points = [(center_x, center_y)]
                num_segments = max(1, int(extent * 2))
                for i in range(num_segments + 1):
                    angle = start_rad + (end_rad - start_rad) * (i / num_segments)
                    x = center_x + radius * np.cos(angle)
                    y = center_y + radius * np.sin(angle)
                    points.append((int(x), int(y)))
                points = np.array(points, np.int32)
                cv2.fillPoly(img, [points], color)
                cv2.polylines(img, [points], isClosed=True, color=(255, 255, 255), thickness=1)
                
                mid_angle = start_angle + extent / 2
                mid_angle_rad = (mid_angle - 90) * (np.pi / 180)
                label_x = int(center_x + (radius + 25) * np.cos(mid_angle_rad))
                label_y = int(center_y + (radius + 25) * np.sin(mid_angle_rad))
                
                if percentage >= 5:
                    cv2.putText(img, hue_name,
                                (label_x - 12, label_y - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
                    cv2.putText(img, f"{percentage:.1f}%",
                                (label_x - 16, label_y + 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
                
                start_angle += extent
            
            legend_y = canvas_h - 30
            legend_x = 10
            for hue_name, percentage in hue_dist.items():
                if percentage < 2:
                    continue
                color = hue_colors.get(hue_name, (136, 136, 136))
                cv2.rectangle(img, (legend_x, legend_y - 8), (legend_x + 12, legend_y + 4), color, -1)
                cv2.putText(img, f"{hue_name}: {percentage:.1f}%", 
                            (legend_x + 18, legend_y), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
                legend_x += 70
                if legend_x > canvas_w - 80:
                    legend_y -= 18
                    legend_x = 10
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG图片", "*.png"), ("JPG图片", "*.jpg"), ("BMP图片", "*.bmp")],
            title="导出饼图图片"
        )
        if not file_path:
            return
        try:
            if not self._write_image_file(file_path, img):
                raise OSError("图像编码或写入失败")
            messagebox.showinfo("成功", f"饼图已导出至：{file_path}")
            self.log_operation("导出饼图图片", f"路径: {file_path}")
        except Exception as e:
            messagebox.showerror("错误", f"导出失败：{str(e)}")

    def toggle_recording(self):
        if self.mode not in ['video', 'camera']:
            messagebox.showwarning("提示", "请先打开视频或摄像头")
            return
        self.is_recording = not self.is_recording
        if self.is_recording:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".avi",
                filetypes=[("AVI视频", "*.avi"), ("MP4视频", "*.mp4")],
                title="保存录制视频"
            )
            if not file_path:
                self.is_recording = False
                return
            if self.roi_rect is not None:
                x1, y1, x2, y2 = self.roi_rect
                if x2 > x1 and y2 > y1:
                    self.recording_roi = (x1, y1, x2, y2)
                    width, height = x2 - x1, y2 - y1
                else:
                    self.recording_roi = None
                    width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            else:
                self.recording_roi = None
                width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width <= 0 or height <= 0:
                messagebox.showerror("错误", "无法获取有效的视频尺寸")
                self.is_recording = False
                self.recording_roi = None
                return
            width = max(2, width - (width % 2))
            height = max(2, height - (height % 2))
            fps = float(self.cap.get(cv2.CAP_PROP_FPS)) if self.mode == 'video' else 25.0
            if fps <= 0:
                fps = 25.0
            file_ext = os.path.splitext(file_path)[1].lower()
            fourcc = cv2.VideoWriter_fourcc(*('mp4v' if file_ext == '.mp4' else 'XVID'))
            self.video_writer = cv2.VideoWriter(file_path, fourcc, fps, (width, height))
            if not self.video_writer.isOpened():
                if self.video_writer is not None:
                    self.video_writer.release()
                    self.video_writer = None
                messagebox.showerror("错误", "无法创建视频文件")
                self.is_recording = False
                self.recording_roi = None
                return
            self.record_btn.config(text="停止录制视频")
            roi_info = f"（ROI: {self.recording_roi}）" if self.recording_roi else "（全图）"
            messagebox.showinfo("提示", f"开始录制视频{roi_info}")
            self.log_operation("开始录制视频", f"路径: {file_path} {roi_info}")
        else:
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            self.record_btn.config(text="开始录制视频")
            messagebox.showinfo("提示", "视频录制完成")
            self.log_operation("结束录制视频", "视频录制完成")
            self.recording_roi = None

    # ---------- 图像处理与显示 ----------
    def process_and_display_frame(self, frame):
        processed, stats, region_desc, blobs, hist_h, hist_s, hist_v, trail = process_frame(
            frame,
            self.h_min.get(), self.h_max.get(),
            self.s_min.get(), self.s_max.get(),
            self.v_min.get(), self.v_max.get(),
            self.roi_rect,
            self.trail_points,
            self.show_trail_var.get()
        )
        self.current_hist_h = hist_h
        self.current_hist_s = hist_s
        self.current_hist_v = hist_v
        self.trail_points = trail
        
        # 计算色温
        if self.roi_rect is not None:
            x1, y1, x2, y2 = self.roi_rect
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(frame.shape[1], x2), min(frame.shape[0], y2)
            cct, cct_desc, temp_type = estimate_color_temperature(frame[y1:y2, x1:x2])
        else:
            cct, cct_desc, temp_type = estimate_color_temperature(frame)
        self.current_cct = cct
        self.current_cct_desc = cct_desc
        self.current_temp_type = temp_type
        
        self.stats_text.set(f"[{region_desc}] {stats}\n色温: {cct}K ({temp_type})")
        self.blob_listbox.delete(0, tk.END)
        for i, blob in enumerate(blobs):
            self.blob_listbox.insert(tk.END, f"色块{i+1}: ({blob['center'][0]},{blob['center'][1]}) 面积{blob['area']}")
        self.last_processed_frame = processed.copy()
        self.display_image(processed)
        draw_histogram(self.hist_canvas, self.current_hist_h, self.current_hist_s, self.current_hist_v, self.hist_channel_var.get())
        
        # 计算色调分布并绘制饼图
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if self.roi_rect is not None:
            x1, y1, x2, y2 = self.roi_rect
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(frame.shape[1], x2), min(frame.shape[0], y2)
            roi_hsv = hsv_frame[y1:y2, x1:x2]
            hue_dist = calculate_hue_distribution(roi_hsv)
        else:
            hue_dist = calculate_hue_distribution(hsv_frame)
        self.current_hue_dist = hue_dist
        draw_pie_chart(self.pie_canvas, hue_dist)

    def display_image(self, img_bgr):
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 10 or canvas_h < 10:
            canvas_w, canvas_h = 640, 480
        h, w = img_bgr.shape[:2]
        scale = min(canvas_w / w, canvas_h / h)
        self.scale_factor = scale
        new_w, new_h = int(w * scale), int(h * scale)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb).resize((new_w, new_h), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(image=img_pil)
        self.canvas.delete("all")
        self.x_offset = (canvas_w - new_w) // 2
        self.y_offset = (canvas_h - new_h) // 2
        self.canvas.create_image(self.x_offset, self.y_offset, anchor=tk.NW, image=self.photo)
        if self.roi_rect is not None:
            x1, y1, x2, y2 = self.roi_rect
            x1_disp = int(x1 * scale) + self.x_offset
            y1_disp = int(y1 * scale) + self.y_offset
            x2_disp = int(x2 * scale) + self.x_offset
            y2_disp = int(y2 * scale) + self.y_offset
            self.canvas.create_rectangle(x1_disp, y1_disp, x2_disp, y2_disp, outline='yellow', width=2)

    # ---------- 鼠标移动显示 HSV ----------
    def on_mouse_motion(self, event):
        if self.current_raw_frame is None:
            self.pixel_hsv_label.config(text="H: -  S: -  V: -")
            return
        h, w = self.current_raw_frame.shape[:2]
        img_x, img_y = self._canvas_to_image_coords(event.x, event.y)
        if 0 <= img_x < w and 0 <= img_y < h:
            bgr = self.current_raw_frame[img_y, img_x]
            hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            self.pixel_hsv_label.config(text=f"H: {hsv[0]}  S: {hsv[1]}  V: {hsv[2]}")
        else:
            self.pixel_hsv_label.config(text="H: -  S: -  V: -")

    # ---------- 主循环 ----------
    def update_frame(self):
        frame = None
        should_display = False
        if self.mode in ['camera', 'video']:
            if self.cap and self.cap.isOpened():
                if not self.is_paused:
                    if self.mode == 'video':
                        self.frame_skip_counter += self.playback_speed
                        frames_to_advance = int(self.frame_skip_counter)
                        if frames_to_advance > 0:
                            self.frame_skip_counter -= frames_to_advance
                            ret = False
                            for _ in range(frames_to_advance):
                                ret, next_frame = self._read_next_video_frame()
                                if not ret:
                                    break
                                frame = next_frame
                            if not ret:
                                self.release_cap()
                                self.canvas.delete("all")
                                cw = self.canvas.winfo_width()
                                ch = self.canvas.winfo_height()
                                self.canvas.create_text(cw/2, ch/2, text="视频播放完毕",
                                                        fill="white", font=("Arial", 16), anchor=tk.CENTER)
                                frame = None
                            else:
                                self.update_progress_display()
                                should_display = True
                    else:
                        ret, frame = self.cap.read()
                        if not ret:
                            frame = None
                        else:
                            should_display = True
            else:
                frame = None
        elif self.mode == 'image':
            if self.static_frame is not None:
                frame = self.static_frame.copy()
                self.current_raw_frame = self.static_frame
                should_display = True
        else:
            self.canvas.delete("all")
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            self.canvas.create_text(cw/2, ch/2, text="请选择输入源",
                                    fill="white", font=("Arial", 16), anchor=tk.CENTER)

        if frame is not None and should_display:
            self.current_raw_frame = frame.copy()
            self.process_and_display_frame(frame)

            # 录制视频写入
            if self.is_recording and self.video_writer is not None:
                if self.recording_roi is not None:
                    x1, y1, x2, y2 = self.recording_roi
                    h, w = frame.shape[:2]
                    x1 = max(0, min(x1, w-1)); x2 = max(0, min(x2, w))
                    y1 = max(0, min(y1, h-1)); y2 = max(0, min(y2, h))
                    if x2 > x1 and y2 > y1:
                        roi_frame = frame[y1:y2, x1:x2]
                        roi_h, roi_w = roi_frame.shape[:2]
                        roi_frame = roi_frame[:roi_h - (roi_h % 2), :roi_w - (roi_w % 2)]
                        if roi_frame.size > 0:
                            self.video_writer.write(roi_frame)
                else:
                    self.video_writer.write(frame)

        self.window.after(30, self.update_frame)

    def on_closing(self):
        self.release_cap()
        self.window.destroy()