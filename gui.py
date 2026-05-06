import tkinter as tk
from tkinter import ttk
import colorsys
import numpy as np
import math


def build_gui(app):
    """在 app 上构建完整界面"""
    # 左侧控制栏（可滚动）
    left_frame = tk.Frame(app.window, width=330, bg='#f0f0f0')
    left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=0, pady=0)
    left_frame.pack_propagate(False)

    canvas = tk.Canvas(left_frame, width=298, bg='#f0f0f0', highlightthickness=0)
    scrollbar = tk.Scrollbar(left_frame, orient=tk.VERTICAL, command=canvas.yview)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    app.control_frame = tk.Frame(canvas, bg='#f0f0f0')
    app.control_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=app.control_frame, anchor=tk.NW)
    canvas.configure(yscrollcommand=scrollbar.set)

    # 鼠标滚轮滚动
    def on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
    app.window.bind("<MouseWheel>", on_mousewheel)
    app.window.bind("<Button-4>", lambda e: canvas.yview_scroll(-1, "units"))
    app.window.bind("<Button-5>", lambda e: canvas.yview_scroll(1, "units"))

    # 视频显示区域
    video_frame = tk.Frame(app.window, bg='black')
    video_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=0, pady=0)

    app.canvas = tk.Canvas(video_frame, bg='black', highlightthickness=0)
    app.canvas.pack(expand=True, fill=tk.BOTH)

    # ---------- 输入源 ----------
    _build_input_frame(app)
    # ---------- 播放控制 ----------
    _build_playback_frame(app)
    # ---------- 保存/导出 ----------
    _build_save_frame(app)
    # ---------- ROI ----------
    _build_roi_frame(app)
    # ---------- 颜色预设 ----------
    _build_color_preset_frame(app)
    # ---------- HSV 阈值 ----------
    _build_hsv_frame(app)
    # ---------- 像素拾色 ----------
    _build_picker_frame(app)
    # ---------- 追踪 ----------
    _build_track_frame(app)
    # ---------- 颜色统计 ----------
    _build_stats_frame(app)
    # ---------- 识别色块 ----------
    _build_blob_frame(app)
    # ---------- 色调直方图 ----------
    _build_histogram_frame(app)
    # ---------- 色调分布饼图 ----------
    _build_pie_chart_frame(app)
    # ---------- 操作日志 ----------
    _build_log_frame(app)


def draw_pie_chart(canvas_obj, hue_distribution):
    """在给定的 Canvas 上绘制色调占比饼图

    Args:
        canvas_obj: tk Canvas 对象
        hue_distribution: 色调分布字典，格式如 {'红': 30.0, '绿': 20.0, ...}
    """
    canvas_obj.delete("all")
    
    width = 280
    height = 180
    
    # 色调对应的颜色
    hue_colors = {
        "红": "#ff4444",
        "橙": "#ff8800",
        "黄": "#ffcc00",
        "绿": "#44ff44",
        "青": "#44ffff",
        "蓝": "#4444ff",
        "紫": "#aa44ff",
        "洋红": "#ff44aa"
    }
    
    # 饼图参数
    center_x = width // 2
    center_y = 70
    radius = 60
    
    if not hue_distribution:
        canvas_obj.create_text(center_x, center_y, text="无数据", fill='gray', font=('Arial', 12))
        return
    
    # 绘制饼图
    start_angle = 0
    for hue_name, percentage in hue_distribution.items():
        if percentage < 0.1:  # 跳过占比太小的色调
            continue
        
        color = hue_colors.get(hue_name, '#888888')
        extent = percentage * 3.6  # 转换为角度
        
        # 绘制扇形
        canvas_obj.create_arc(
            center_x - radius, center_y - radius,
            center_x + radius, center_y + radius,
            start=start_angle, extent=extent,
            fill=color, outline='white', width=1
        )
        
        # 计算标签位置（在扇形外侧）
        mid_angle = start_angle + extent / 2
        mid_angle_rad = (mid_angle - 90) * (3.14159 / 180)
        label_x = center_x + (radius + 25) * math.cos(mid_angle_rad)
        label_y = center_y + (radius + 25) * math.sin(mid_angle_rad)
        
        # 只显示占比大于5%的标签
        if percentage >= 5:
            canvas_obj.create_text(label_x, label_y, 
                                  text=f"{hue_name}\n{percentage:.1f}%", 
                                  fill='black', font=('Arial', 8),
                                  anchor='center')
        
        start_angle += extent
    
    # 绘制图例
    legend_y = height - 30
    legend_x = 10
    for i, (hue_name, percentage) in enumerate(hue_distribution.items()):
        if percentage < 2:  # 跳过占比太小的色调
            continue
        color = hue_colors.get(hue_name, '#888888')
        canvas_obj.create_rectangle(legend_x, legend_y - 8, legend_x + 12, legend_y + 4, fill=color)
        canvas_obj.create_text(legend_x + 18, legend_y, 
                              text=f"{hue_name}: {percentage:.1f}%", 
                              fill='black', font=('Arial', 8), anchor='w')
        legend_x += 70
        if legend_x > width - 80:
            legend_y -= 18
            legend_x = 10


def draw_histogram(canvas_obj, hist_h, hist_s, hist_v, channel_mode='H'):
    """在给定的 Canvas 上绘制直方图

    Args:
        canvas_obj: tk Canvas 对象
        hist_h: H通道直方图数据 (18 bins)
        hist_s: S通道直方图数据 (18 bins)
        hist_v: V通道直方图数据 (18 bins)
        channel_mode: 'H', 'S', 'V', 或 'Overlay'
    """
    canvas_obj.delete("all")
    if hist_h is None or len(hist_h) == 0:
        hist_h = np.zeros(18)
    if hist_s is None or len(hist_s) == 0:
        hist_s = np.zeros(18)
    if hist_v is None or len(hist_v) == 0:
        hist_v = np.zeros(18)

    canvas_w = 280
    canvas_h = 150
    margin_left, margin_right = 30, 10
    margin_top, margin_bottom = 10, 20
    bar_area_w = canvas_w - margin_left - margin_right
    bar_area_h = canvas_h - margin_top - margin_bottom
    bin_count = len(hist_h)
    bar_width = bar_area_w / bin_count

    def bin_color_h(bin_idx):
        hue_angle = bin_idx * 10 + 5
        h_norm = hue_angle / 179.0
        r, g, b = colorsys.hsv_to_rgb(h_norm, 1.0, 1.0)
        return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"

    def bin_color_s(bin_idx):
        sat = bin_idx / 17.0
        return f"#{int(sat * 255):02x}{int(sat * 128):02x}{int(sat * 128):02x}"

    def bin_color_v(bin_idx):
        val = bin_idx / 17.0
        gray = int(val * 255)
        return f"#{gray:02x}{gray:02x}{gray:02x}"

    if channel_mode == 'H':
        max_val = np.max(hist_h) if np.max(hist_h) > 0 else 1
        for i, val in enumerate(hist_h):
            x0 = margin_left + i * bar_width
            x1 = x0 + bar_width - 1
            height = (val / max_val) * bar_area_h
            y1 = canvas_h - margin_bottom
            y0 = y1 - height
            color = bin_color_h(i)
            canvas_obj.create_rectangle(x0, y0, x1, y1, fill=color, outline='')
            if i % 3 == 0:
                canvas_obj.create_text(x0 + bar_width / 2, y1 + 10,
                                       text=str(i * 10), font=('Arial', 7), fill='black')
        canvas_obj.create_text(canvas_w / 2, canvas_h - 5,
                               text='H (0-180)', font=('Arial', 8), fill='black')
    elif channel_mode == 'S':
        max_val = np.max(hist_s) if np.max(hist_s) > 0 else 1
        for i, val in enumerate(hist_s):
            x0 = margin_left + i * bar_width
            x1 = x0 + bar_width - 1
            height = (val / max_val) * bar_area_h
            y1 = canvas_h - margin_bottom
            y0 = y1 - height
            color = bin_color_s(i)
            canvas_obj.create_rectangle(x0, y0, x1, y1, fill=color, outline='')
            if i % 3 == 0:
                canvas_obj.create_text(x0 + bar_width / 2, y1 + 10,
                                       text=str(i * 14), font=('Arial', 7), fill='black')
        canvas_obj.create_text(canvas_w / 2, canvas_h - 5,
                               text='S (0-255)', font=('Arial', 8), fill='black')
    elif channel_mode == 'V':
        max_val = np.max(hist_v) if np.max(hist_v) > 0 else 1
        for i, val in enumerate(hist_v):
            x0 = margin_left + i * bar_width
            x1 = x0 + bar_width - 1
            height = (val / max_val) * bar_area_h
            y1 = canvas_h - margin_bottom
            y0 = y1 - height
            color = bin_color_v(i)
            canvas_obj.create_rectangle(x0, y0, x1, y1, fill=color, outline='')
            if i % 3 == 0:
                canvas_obj.create_text(x0 + bar_width / 2, y1 + 10,
                                       text=str(i * 14), font=('Arial', 7), fill='black')
        canvas_obj.create_text(canvas_w / 2, canvas_h - 5,
                               text='V (0-255)', font=('Arial', 8), fill='black')
    elif channel_mode == 'Overlay':
        max_h = np.max(hist_h) if np.max(hist_h) > 0 else 1
        max_s = np.max(hist_s) if np.max(hist_s) > 0 else 1
        max_v = np.max(hist_v) if np.max(hist_v) > 0 else 1
        max_val = max(max_h, max_s, max_v)

        for i in range(bin_count):
            x0 = margin_left + i * bar_width
            x1 = x0 + bar_width - 1

            h_height = (hist_h[i] / max_val) * bar_area_h * 0.45
            s_height = (hist_s[i] / max_val) * bar_area_h * 0.45
            v_height = (hist_v[i] / max_val) * bar_area_h * 0.45

            base_y = canvas_h - margin_bottom

            v_y0 = base_y - v_height
            canvas_obj.create_rectangle(x0, v_y0, x1, base_y, fill='#808080', outline='')

            s_y0 = v_y0 - s_height
            canvas_obj.create_rectangle(x0, s_y0, x1, v_y0, fill='#ff6666', outline='')

            h_y0 = s_y0 - h_height
            canvas_obj.create_rectangle(x0, h_y0, x1, s_y0, fill='#6666ff', outline='')

            if i % 3 == 0:
                canvas_obj.create_text(x0 + bar_width / 2, base_y + 10,
                                       text=str(i * 10), font=('Arial', 7), fill='black')

        legend_y = margin_top + 5
        canvas_obj.create_rectangle(margin_left, legend_y, margin_left + 15, legend_y + 10, fill='#6666ff')
        canvas_obj.create_text(margin_left + 20, legend_y + 5, text='H', font=('Arial', 7), anchor='w', fill='black')
        canvas_obj.create_rectangle(margin_left + 40, legend_y, margin_left + 55, legend_y + 10, fill='#ff6666')
        canvas_obj.create_text(margin_left + 60, legend_y + 5, text='S', font=('Arial', 7), anchor='w', fill='black')
        canvas_obj.create_rectangle(margin_left + 80, legend_y, margin_left + 95, legend_y + 10, fill='#808080')
        canvas_obj.create_text(margin_left + 100, legend_y + 5, text='V', font=('Arial', 7), anchor='w', fill='black')

        canvas_obj.create_text(canvas_w / 2, canvas_h - 5,
                               text='H/S/V Overlay', font=('Arial', 8), fill='black')


# ------------------------- 各部分构建函数（私有） -------------------------
def _build_input_frame(app):
    btn_frame = tk.LabelFrame(app.control_frame, text="输入源", bg='#f0f0f0', padx=5, pady=2)
    btn_frame.pack(fill=tk.X, padx=5, pady=5)

    tk.Button(btn_frame, text="打开图片", command=app.open_image).pack(fill=tk.X, padx=3, pady=2)
    tk.Button(btn_frame, text="打开视频", command=app.open_video).pack(fill=tk.X, padx=3, pady=2)
    
    cam_select_frame = tk.Frame(btn_frame, bg='#f0f0f0')
    cam_select_frame.pack(fill=tk.X, padx=3, pady=2)
    tk.Label(cam_select_frame, text="摄像头:", bg='#f0f0f0').pack(side=tk.LEFT)
    app.camera_combo = ttk.Combobox(cam_select_frame, textvariable=app.selected_camera_index,
                                    state="readonly", width=4)
    app.camera_combo.pack(side=tk.LEFT, padx=2)
    app.camera_combo.bind('<<ComboboxSelected>>', lambda e: app.log_operation("摄像头切换", f"切换到摄像头 {app.selected_camera_index.get()}"))
    tk.Button(cam_select_frame, text="刷新", command=app.scan_cameras,
              bg='#e0e0e0').pack(side=tk.LEFT)
    tk.Button(btn_frame, text="打开摄像头", command=app.open_camera).pack(fill=tk.X, padx=3, pady=2)


def _build_playback_frame(app):
    play_frame = tk.LabelFrame(app.control_frame, text="播放控制", bg='#f0f0f0', padx=5, pady=2)
    play_frame.pack(fill=tk.X, padx=5, pady=5)

    app.play_btn = tk.Button(play_frame, text="暂停", command=app.toggle_play)
    app.play_btn.pack(fill=tk.X, padx=3, pady=2)

    tk.Button(play_frame, text="逐帧前进", command=app.step_forward).pack(fill=tk.X, padx=3, pady=2)

    app.progress_bar = ttk.Scale(play_frame, variable=app.progress_var, from_=0, to=100,
                                 orient=tk.HORIZONTAL, command=app.on_progress_change)
    app.progress_bar.pack(fill=tk.X, padx=3, pady=2)
    app.progress_label = tk.Label(play_frame, text="00:00 / 00:00", bg='#f0f0f0')
    app.progress_label.pack(anchor='w', padx=3)

    speed_frame = tk.Frame(play_frame, bg='#f0f0f0')
    speed_frame.pack(fill=tk.X, padx=3, pady=2)
    tk.Label(speed_frame, text="播放速度:", bg='#f0f0f0').pack(side=tk.LEFT)
    app.speed_var = tk.StringVar(value='1.0')
    speed_menu = ttk.Combobox(speed_frame, textvariable=app.speed_var, values=['0.5', '1.0', '2.0'],
                              state='readonly', width=5)
    speed_menu.pack(side=tk.LEFT, padx=2)
    speed_menu.bind('<<ComboboxSelected>>', lambda e: app.set_playback_speed(float(app.speed_var.get())))


def _build_save_frame(app):
    save_frame = tk.LabelFrame(app.control_frame, text="保存/导出", bg='#f0f0f0', padx=5, pady=2)
    save_frame.pack(fill=tk.X, padx=5, pady=5)

    tk.Button(save_frame, text="保存当前帧", command=app.save_current_frame).pack(fill=tk.X, padx=3, pady=2)

    app.record_btn = tk.Button(save_frame, text="开始录制视频", command=app.toggle_recording)
    app.record_btn.pack(fill=tk.X, padx=3, pady=2)


def _build_roi_frame(app):
    roi_frame = tk.LabelFrame(app.control_frame, text="ROI 区域", bg='#f0f0f0', padx=5, pady=2)
    roi_frame.pack(fill=tk.X, padx=5, pady=5)

    app.roi_status_label = tk.Label(roi_frame, text="未选择 ROI", fg="red", bg='#f0f0f0')
    app.roi_status_label.pack(anchor='w', padx=3)
    tk.Button(roi_frame, text="清除 ROI", command=app.clear_roi).pack(fill=tk.X, padx=3, pady=2)


def _build_color_preset_frame(app):
    preset_frame = tk.LabelFrame(app.control_frame, text="颜色预设", bg='#f0f0f0', padx=5, pady=2)
    preset_frame.pack(fill=tk.X, padx=5, pady=5)

    app.color_var = tk.StringVar(value='red')
    for color in ['red', 'green', 'blue']:
        tk.Radiobutton(preset_frame, text=color.capitalize(), variable=app.color_var,
                       value=color, command=app.on_color_preset, bg='#f0f0f0').pack(anchor='w', padx=3)


def _build_hsv_frame(app):
    from constants import COLOR_PRESETS
    hsv_frame = tk.LabelFrame(app.control_frame, text="HSV 阈值 (手动调节)", bg='#f0f0f0', padx=5, pady=2)
    hsv_frame.pack(fill=tk.X, padx=5, pady=5)

    # 记录HSV变化的标志，避免重复记录
    app.hsv_log_pending = False
    
    def log_hsv_change(*args):
        if app.hsv_log_pending:
            return
        app.hsv_log_pending = True
        h_min = app.h_min.get()
        h_max = app.h_max.get()
        s_min = app.s_min.get()
        s_max = app.s_max.get()
        v_min = app.v_min.get()
        v_max = app.v_max.get()
        app.log_operation("HSV调节", f"H: [{h_min},{h_max}] S: [{s_min},{s_max}] V: [{v_min},{v_max}]")
        # 延迟重置标志，避免短时间内多次记录
        app.window.after(500, lambda: setattr(app, 'hsv_log_pending', False))

    def create_hsv_row(parent, label_text, scale_var, min_val, max_val):
        row_frame = tk.Frame(parent, bg='#f0f0f0')
        row_frame.pack(fill=tk.X, padx=3, pady=1)
        
        scale = tk.Scale(row_frame, from_=min_val, to=max_val, orient=tk.HORIZONTAL, 
                         label=label_text, bg='#f0f0f0', variable=scale_var)
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        entry = tk.Entry(row_frame, width=5)
        entry.pack(side=tk.RIGHT, padx=2)
        
        def sync_scale_to_entry(*args):
            entry.delete(0, tk.END)
            entry.insert(0, str(scale_var.get()))
        
        def sync_entry_to_scale(event):
            try:
                val = int(entry.get())
                val = max(min_val, min(max_val, val))
                scale_var.set(val)
            except ValueError:
                sync_scale_to_entry()
        
        scale_var.trace('w', sync_scale_to_entry)
        entry.bind('<FocusOut>', sync_entry_to_scale)
        entry.bind('<Return>', sync_entry_to_scale)
        
        # 添加HSV变化日志记录
        scale_var.trace('w', log_hsv_change)
        
        return scale, entry

    app.h_min = tk.IntVar()
    app.h_max = tk.IntVar()
    app.s_min = tk.IntVar()
    app.s_max = tk.IntVar()
    app.v_min = tk.IntVar()
    app.v_max = tk.IntVar()

    app.h_min_scale, app.h_min_entry = create_hsv_row(hsv_frame, "H Min", app.h_min, 0, 179)
    app.h_max_scale, app.h_max_entry = create_hsv_row(hsv_frame, "H Max", app.h_max, 0, 179)
    app.s_min_scale, app.s_min_entry = create_hsv_row(hsv_frame, "S Min", app.s_min, 0, 255)
    app.s_max_scale, app.s_max_entry = create_hsv_row(hsv_frame, "S Max", app.s_max, 0, 255)
    app.v_min_scale, app.v_min_entry = create_hsv_row(hsv_frame, "V Min", app.v_min, 0, 255)
    app.v_max_scale, app.v_max_entry = create_hsv_row(hsv_frame, "V Max", app.v_max, 0, 255)

    # 设为默认红色预设
    lower, upper = COLOR_PRESETS['red']
    app.h_min.set(lower[0]); app.h_max.set(upper[0])
    app.s_min.set(lower[1]); app.s_max.set(upper[1])
    app.v_min.set(lower[2]); app.v_max.set(upper[2])


def _build_track_frame(app):
    track_frame = tk.LabelFrame(app.control_frame, text="追踪", bg='#f0f0f0', padx=5, pady=2)
    track_frame.pack(fill=tk.X, padx=5, pady=5)

    app.show_trail_var = tk.BooleanVar(value=True)
    tk.Checkbutton(track_frame, text="显示轨迹", variable=app.show_trail_var, bg='#f0f0f0').pack(anchor='w', padx=3)
    tk.Button(track_frame, text="清除轨迹", command=app.clear_trail).pack(fill=tk.X, padx=3, pady=2)


def _build_stats_frame(app):
    stats_frame = tk.LabelFrame(app.control_frame, text="颜色统计", bg='#f0f0f0', padx=5, pady=2)
    stats_frame.pack(fill=tk.X, padx=5, pady=5)

    app.stats_text = tk.StringVar(value="等待输入...")
    tk.Label(stats_frame, textvariable=app.stats_text, justify=tk.LEFT, anchor='w', bg='#f0f0f0').pack(fill=tk.X, padx=3)


def _build_blob_frame(app):
    blob_frame = tk.LabelFrame(app.control_frame, text="识别色块", bg='#f0f0f0', padx=5, pady=2)
    blob_frame.pack(fill=tk.X, padx=5, pady=5)

    app.blob_listbox = tk.Listbox(blob_frame, height=6, bg='white')
    app.blob_listbox.pack(fill=tk.BOTH, padx=3, pady=3)


def _build_histogram_frame(app):
    hist_frame = tk.LabelFrame(app.control_frame, text="直方图 (H/S/V)", bg='#f0f0f0', padx=5, pady=2)
    hist_frame.pack(fill=tk.X, padx=5, pady=5)

    app.hist_channel_var = tk.StringVar(value='H')

    channel_btn_frame = tk.Frame(hist_frame, bg='#f0f0f0')
    channel_btn_frame.pack(fill=tk.X, padx=3, pady=2)

    def on_channel_change(channel):
        app.hist_channel_var.set(channel)
        draw_histogram(app.hist_canvas, app.current_hist_h, app.current_hist_s, app.current_hist_v, channel)

    app.hist_btn_h = tk.Button(channel_btn_frame, text="H", width=4,
                                command=lambda: on_channel_change('H'))
    app.hist_btn_h.pack(side=tk.LEFT, padx=1)
    app.hist_btn_s = tk.Button(channel_btn_frame, text="S", width=4,
                                command=lambda: on_channel_change('S'))
    app.hist_btn_s.pack(side=tk.LEFT, padx=1)
    app.hist_btn_v = tk.Button(channel_btn_frame, text="V", width=4,
                                command=lambda: on_channel_change('V'))
    app.hist_btn_v.pack(side=tk.LEFT, padx=1)
    app.hist_btn_overlay = tk.Button(channel_btn_frame, text="Overlay", width=6,
                                     command=lambda: on_channel_change('Overlay'))
    app.hist_btn_overlay.pack(side=tk.LEFT, padx=1)

    app.hist_canvas = tk.Canvas(hist_frame, width=280, height=150, bg='white', highlightthickness=0)
    app.hist_canvas.pack(padx=3, pady=3)

    export_btn_frame = tk.Frame(hist_frame, bg='#f0f0f0')
    export_btn_frame.pack(fill=tk.X, padx=3, pady=2)
    tk.Button(export_btn_frame, text="导出图片", command=app.export_hist_image).pack(side=tk.LEFT, padx=1)
    tk.Button(export_btn_frame, text="导出CSV", command=app.export_hist_csv).pack(side=tk.LEFT, padx=1)


def _build_pie_chart_frame(app):
    pie_frame = tk.LabelFrame(app.control_frame, text="色调分布饼图", bg='#f0f0f0', padx=5, pady=2)
    pie_frame.pack(fill=tk.X, padx=5, pady=5)

    app.pie_canvas = tk.Canvas(pie_frame, width=280, height=180, bg='white', highlightthickness=0)
    app.pie_canvas.pack(padx=3, pady=3)

    export_btn_frame = tk.Frame(pie_frame, bg='#f0f0f0')
    export_btn_frame.pack(fill=tk.X, padx=3, pady=2)
    tk.Button(export_btn_frame, text="导出图片", command=app.export_pie_image).pack(fill=tk.X)


def _build_log_frame(app):
    log_frame = tk.LabelFrame(app.control_frame, text="操作日志", bg='#f0f0f0', padx=5, pady=2)
    log_frame.pack(fill=tk.X, padx=5, pady=5)

    # 水平滚动条
    log_xscroll = tk.Scrollbar(log_frame, orient=tk.HORIZONTAL)
    log_xscroll.pack(side=tk.BOTTOM, fill=tk.X)

    # 日志列表框
    app.log_listbox = tk.Listbox(log_frame, height=8, bg='white', font=('Arial', 9),
                                  xscrollcommand=log_xscroll.set)
    app.log_listbox.pack(fill=tk.BOTH, padx=3, pady=3)

    # 关联滚动条
    log_xscroll.config(command=app.log_listbox.xview)

    # 导出按钮
    tk.Button(log_frame, text="导出日志为TXT", command=app.export_logs).pack(fill=tk.X, padx=3, pady=2)


def _build_picker_frame(app):
    picker_frame = tk.LabelFrame(app.control_frame, text="像素拾色 (HSV)", bg='#f0f0f0', padx=5, pady=2)
    picker_frame.pack(fill=tk.X, padx=5, pady=5)
    app.pixel_hsv_label = tk.Label(picker_frame, text="H: -  S: -  V: -", bg='#f0f0f0', anchor='w')
    app.pixel_hsv_label.pack(fill=tk.X, padx=3)
    tk.Checkbutton(picker_frame, text="吸管取色模式（点击画面取色）", variable=app.picker_mode, bg='#f0f0f0').pack(
        anchor='w', padx=3)
