import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe
import matplotlib.font_manager as fm
import numpy as np

# ── Chinese font ──────────────────────────────────────────────────────────
_fp = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def F(size=12): return fm.FontProperties(fname=_fp, size=size)
def FB(size=12):
    p = fm.FontProperties(fname=_fp, size=size)
    p.set_weight('bold')
    return p

# ── canvas ────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(20, 14))
ax.set_xlim(0, 20)
ax.set_ylim(0, 14)
ax.axis('off')
fig.patch.set_facecolor('#0D1B2A')
ax.set_facecolor('#0D1B2A')

# subtle grid lines
for y in np.arange(1, 14, 1):
    ax.axhline(y, color='#1E3A5F', lw=0.4, alpha=0.5, zorder=0)

# ── palette ───────────────────────────────────────────────────────────────
HW   = '#1565C0'
SDK  = '#0D47A1'
INF  = '#4A148C'
DIST = '#00695C'
VA   = '#BF360C'
VB   = '#1B5E20'
ROS  = '#B71C1C'
DARK = '#263238'
GREY = '#37474F'

# ── helpers ───────────────────────────────────────────────────────────────
def box(x, y, w, h, color, title, sub='', r=0.35, alpha=0.93):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle=f'round,pad=0.05,rounding_size={r}',
                          linewidth=1.8, edgecolor='#ECEFF1',
                          facecolor=color, alpha=alpha, zorder=3)
    ax.add_patch(rect)
    ty = y + h/2 + (0.22 if sub else 0)
    ax.text(x+w/2, ty, title, ha='center', va='center',
            color='white', zorder=4, fontproperties=FB(13))
    if sub:
        ax.text(x+w/2, y+h/2-0.30, sub, ha='center', va='center',
                color='#B0BEC5', zorder=4, fontproperties=F(9))

def arrow(x1, y1, x2, y2, label='', lw=2.0):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#90CAF9',
                                lw=lw, connectionstyle='arc3,rad=0.0'),
                zorder=5)
    if label:
        mx, my = (x1+x2)/2+0.1, (y1+y2)/2
        ax.text(mx, my, label, color='#FFD54F', va='center',
                zorder=6, fontproperties=F(8.5),
                path_effects=[pe.withStroke(linewidth=2, foreground='#0D1B2A')])

def side_label(y, text):
    ax.text(0.25, y, text, color='#546E7A', va='center',
            rotation=0, zorder=6, fontproperties=F(9),
            style='italic')

# ══════════════════════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════════════════════
ax.text(10, 13.5, '基于双目相机的目标检测系统 — 架构图',
        ha='center', va='center', color='white',
        zorder=6, fontproperties=FB(18),
        path_effects=[pe.withStroke(linewidth=4, foreground='#0D1B2A')])

# ══════════════════════════════════════════════════════════
# L1 — HARDWARE
# ══════════════════════════════════════════════════════════
side_label(11.85, '硬件层')
box(7, 11.2, 6, 1.3, HW, 'ZED 双目相机', 'Stereo Camera  |  30 FPS  |  USB 3.0', r=0.4)

# ══════════════════════════════════════════════════════════
# L2 — SDK
# ══════════════════════════════════════════════════════════
side_label(9.95, 'SDK 层')
box(3.5, 9.3, 13, 1.3, SDK,
    'ZED SDK   (sl::Camera)',
    'retrieveImage()  ·  retrieveMeasure(DEPTH)  ·  retrieveMeasure(XYZRGBA)')
arrow(10, 11.2, 10, 10.6, 'USB 3.0')

# ══════════════════════════════════════════════════════════
# L3 — TWO MODES
# ══════════════════════════════════════════════════════════
side_label(8.1, '运行层')
box(1.0, 7.4, 5.5, 1.3, VA, '模式 A  —  main5.cpp', '独立程序  ·  直接调用 ZED SDK')
box(8.5, 7.4, 9.5, 1.3, ROS, '模式 B  —  ZED ROS2 Wrapper', '发布标准 ROS2 Topics')

arrow(6.5, 9.3, 3.5, 8.7, '')
arrow(13.5, 9.3, 13.5, 8.7, '')

# ROS topics strip
box(8.5, 5.8, 9.5, 1.3, GREY,
    '/zed/zed_node/  Topics',
    'rgb/image  ·  depth  ·  point_cloud  ·  odom  ·  path_odom', r=0.3)
arrow(13.25, 7.4, 13.25, 7.1, '')

# ══════════════════════════════════════════════════════════
# L4 — INFERENCE
# ══════════════════════════════════════════════════════════
side_label(4.45, '推理层')
box(3.5, 3.8, 13, 1.3, INF,
    'YOLOv8 推理   (OpenVINO · CPU · best.xml)',
    'letterbox → blobFromImage → InferRequest → 输出[8400,23] → 置信度过滤(>0.5) → NMS(IoU>0.5)')

arrow(3.5, 7.4, 5.8, 5.1, '')
arrow(13.25, 5.8, 10.5, 5.1, '')
arrow(9.0, 5.8, 9.0, 5.1, '')
arrow(8.0, 3.8, 8.0, 3.55, '检测框+中心点')

# ══════════════════════════════════════════════════════════
# L5 — 3D DISTANCE
# ══════════════════════════════════════════════════════════
side_label(2.9, '测距层')
box(3.5, 2.2, 13, 1.3, DIST,
    '3D 测距   point_cloud.getValue(cx, cy)',
    'sl::float4(X, Y, Z)  →  distance = √(X²+Y²+Z²) / 1000  →  单位: 米')

# ══════════════════════════════════════════════════════════
# L6 — VIZ
# ══════════════════════════════════════════════════════════
side_label(1.15, '可视化层')
box(1.0, 0.5, 7.5, 1.3, VA, '模式 A  —  OpenCV imshow()',
    '红色 BBox  ·  绿色中心点  ·  距离标签')
box(11.0, 0.5, 7.5, 1.3, VB, '模式 B  —  RViz2',
    'PointCloud2  ·  Path  ·  Image')

arrow(4.0, 2.2, 4.5, 1.8, '')
arrow(14.5, 2.2, 14.5, 1.8, '')

# ══════════════════════════════════════════════════════════
# LEGEND
# ══════════════════════════════════════════════════════════
items = [
    (HW,   '硬件/相机'),
    (SDK,  'ZED SDK'),
    (INF,  '推理引擎'),
    (DIST, '3D 测距'),
    (VA,   '模式A (独立)'),
    (VB,   '模式B (ROS2)'),
    (ROS,  'ROS2 Wrapper'),
]
lx, ly = 17.2, 7.2
ax.text(lx+0.6, ly+0.5, '图例', ha='center', color='white',
        zorder=6, fontproperties=FB(10.5))
for i, (c, name) in enumerate(items):
    rect = FancyBboxPatch((lx, ly - i*0.62), 0.38, 0.38,
                          boxstyle='round,pad=0.03',
                          facecolor=c, edgecolor='white', lw=0.8, zorder=6)
    ax.add_patch(rect)
    ax.text(lx+0.55, ly - i*0.62 + 0.19, name, color='white',
            va='center', zorder=6, fontproperties=F(9))

# ── save ─────────────────────────────────────────────────────────────────
plt.savefig('/home/sun/ladar3-main/system_arch.png',
            dpi=180, bbox_inches='tight',
            facecolor='#0D1B2A')
print("saved ok")
