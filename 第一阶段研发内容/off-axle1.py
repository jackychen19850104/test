import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon
#########off-axle（非同轴铰接）三轮阿克曼牵引车 + 全挂车########
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 黑体，Windows自带
plt.rcParams["axes.unicode_minus"] = False
# ===================== 1. 车辆参数【更新为三轮牵引车CAD参数】=====================
TRACTOR_LEN, TRACTOR_WID = 1.82, 1.06   # 牵引车本体长宽(m)
TRAILER_LEN, TRAILER_WID = 2.5, 1.3     # 挂车矩形：长2.5m x 宽1.3m
REAR_OVERHANG = 0.45                    # 牵引车后驱动轴到车尾距离
# =========【重点更新】L1 轴距 = 前转向轮中心 到后双驱动轮中心距离，CAD：908.59mm
L1 = 0.91                                
# ---- 全挂车（full-trailer）连接：插销固定在牵引车车尾 ----
Lh = REAR_OVERHANG                      # 后轴 -> 插销（插销就在车尾正后方）
DRAWBAR_LEN = 0.8                       # 连接杆长度：插销 -> 挂车前端
DRAWBAR_WID = 0.2                       # 连接杆显示宽度
L2 = DRAWBAR_LEN + TRAILER_LEN/2        # 插销 -> 挂车后轴 

v_max = 2.0        
delta_max = np.radians(30)              # 前轮转向角最大 ±30°
dt = 0.05
sim_time = 15
# 和第二版保持一致的阈值，用于文字变色
BETA_SOFT_LIMIT_DEG = 30.0
BETA_WARN_LIMIT_DEG = 32.0
# ===================== 2. 运动学模型【方程无需改动，天然适配三轮阿克曼】 =====================
# 状态 X = [x1, y1, theta1, theta2]
# x1,y1: 牵引车【后驱动轴中心】; theta1: 牵引车航向; theta2: 挂车航向
# beta = theta1 - theta2 铰链折角
# v：牵引车后轴中心点的前进线速度；delta：前轮转向角
# L1：牵引车轴距（前转向轮→后驱动轮）；Lh：后轴 → 铰接插销的距离（off-axle关键参数）
# L2：铰接插销 → 挂车后轴的距离
def kinematics_model(state, v, delta):
    """off-axle（插销位于后轴之后）三轮阿克曼牵引车+全挂车运动学"""
    x1, y1, th1, th2 = state
    beta = th1 - th2  #beta>0：挂车向牵引车左侧偏折
    #牵引车后轴中心点世界坐标速度
    dx1 = v * np.cos(th1)
    dy1 = v * np.sin(th1)
    # 阿克曼横摆角速度公式，三轮/四轮阿克曼通用
    dth1 = v * np.tan(delta) / L1   
    # 插销速度 = 后轴速度 + 牵引车旋转带来的附加速度(Lh*dth1)
    # dth2挂车的横摆角速度；- Lh * dth1 * np.cos(beta)` 是RWA后部放大效应项
    dth2 = (v * np.sin(beta) - Lh * dth1 * np.cos(beta)) / L2   
    return np.array([dx1, dy1, dth1, dth2])

# ===================== 3. 几何计算 =====================
def hitch_point(state):
    """求插销(铰接点)位置"""
    return (state[0] - Lh * np.cos(state[2]),
            state[1] - Lh * np.sin(state[2]))
def trailer_axle(state):
    """挂车后轴位置：插销沿挂车航向后退 L2"""
    xh, yh = hitch_point(state)
    return (xh - L2 * np.cos(state[3]), yh - L2 * np.sin(state[3]))

def rect_corners(ref, heading, length, width, offset):
    """矩形车体4角点。offset: 车体中心沿航向相对参考点的偏移"""
    cx = ref[0] + offset * np.cos(heading)
    cy = ref[1] + offset * np.sin(heading)
    c, s = np.cos(heading), np.sin(heading)
    hl, hw = length / 2, width / 2
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([cx, cy])

# =========【修改】三轮牵引车轮廓函数，适配单前轮+双后轮几何包络=========
def tractor_corners(state):
    """
    三轮阿克曼牵引车轮廓：
    - 车体主体保持长方形
    - 前转向轮区域单独以小矩形/小圆表示
    - 输出的是用于碰撞检测的凸包
    """
    x1, y1, th1, _ = state
    c, s = np.cos(th1), np.sin(th1)

    # 后驱动轴中心为基准
    # 车体矩形：从车尾 -REAR_OVERHANG 到前车身 L1 - FRONT_OVERHANG
    # 假设前车身到前轮中心还有一点超出，这里先保留矩形主体
    body_rear = -REAR_OVERHANG
    body_front = L1 - 0.12   # 前车身结束位置，略小于前轮中心 L1
    half_w = TRACTOR_WID / 2

    # 长方形四个角点
    pts_local = np.array([
        [body_rear, -half_w],
        [body_rear,  half_w],
        [body_front, half_w],
        [body_front, -half_w],
        [body_rear, -half_w],
    ])

    R = np.array([[c, -s], [s, c]])
    pts_world = pts_local @ R.T + np.array([x1, y1])
    return pts_world


def trailer_corners(state):
    """挂车矩形（前端在插销后方DRAWBAR_LEN处）"""
    return rect_corners(hitch_point(state), state[3],
                        TRAILER_LEN, TRAILER_WID, -(DRAWBAR_LEN + TRAILER_LEN/2))
def drawbar_corners(state):
    """连接杆矩形：从插销沿挂车航向延伸DRAWBAR_LEN到挂车前端"""
    return rect_corners(hitch_point(state), state[3],
                        DRAWBAR_LEN, DRAWBAR_WID, -DRAWBAR_LEN/2)

def draw_bodies(ax, state, alpha=1.0):
    """绘制三轮牵引车、连接杆、挂车、铰接插销"""
    tractor_poly = Polygon(tractor_corners(state), closed=True,
                           fc="#7FB3D5", ec="k", lw=1.5, alpha=alpha)
    ax.add_patch(tractor_poly)
    ax.add_patch(Polygon(drawbar_corners(state), closed=True,
                         fc="#5D6D7E", ec="k", lw=1.0, alpha=alpha))
    ax.add_patch(Polygon(trailer_corners(state), closed=True,
                         fc="#F1948A", ec="k", lw=1.5, alpha=alpha))
    xh, yh = hitch_point(state)
    ax.plot(xh, yh, "ks", ms=7, zorder=5)
    # 额外绘制前转向轮标记，可视化前轮位置
    x_front = state[0] + 0.6 * L1 * np.cos(state[2])
    y_front = state[1] + 0.6 * L1 * np.sin(state[2])

    ax.plot(x_front, y_front, "ro", ms=8, zorder=5)

# ===================== 4. 仿真 =====================
t_list = np.arange(0, sim_time, dt)
state = np.array([0.0, 0.0, 0.0, 0.0])
state_log = []
beta_log = []    # 新增：保存每一步beta角度，给动画用
u_v = np.full_like(t_list, 1.0)        # 恒速1m/s
u_delta = np.zeros_like(t_list)
u_delta[int(5/dt):] = np.radians(12)    # 5秒后前轮打12°转向

for i, t in enumerate(t_list):
    v = u_v[i]
    delta = np.clip(u_delta[i], -delta_max, delta_max)
    state = state + kinematics_model(state, v, delta) * dt
    
    # =========实时计算铰接折角并做超限告警=========
    beta = state[2] - state[3]
    beta_deg = np.degrees(beta)
    beta_limit = 30.0   # 设定最大铰接折角 ±30°
    if abs(beta_deg) > beta_limit:
        print(f"【警告Jackknife风险】t={t:.2f}s，beta={beta_deg:.2f}°，超过限值{beta_limit}°")
    # ==============================================
    
    state_log.append(state.copy())
    beta_log.append(beta_deg)
state_log = np.array(state_log)
x1_log, y1_log = state_log[:, 0], state_log[:, 1]
th1_log, th2_log = state_log[:, 2], state_log[:, 3]
xh_log = x1_log - Lh * np.cos(th1_log)
yh_log = y1_log - Lh * np.sin(th1_log)
x2_log = xh_log - L2 * np.cos(th2_log)   # 挂车后轴轨迹
y2_log = yh_log - L2 * np.sin(th2_log)

# ===================== 5. 轨迹图 =====================
plt.figure(figsize=(9, 7))
plt.plot(x1_log, y1_log, "b", label="牵引车后驱动轴轨迹", lw=2)
plt.plot(x2_log, y2_log, "r", label="挂车后轴轨迹", lw=2)
ax1 = plt.gca()
ax1.set_aspect("equal")
draw_bodies(ax1, state_log[0], alpha=0.4)   # 起始姿态（半透明）
draw_bodies(ax1, state_log[-1])             # 结束姿态
plt.text(state_log[0][0], state_log[0][1], " 起点", va="bottom")
plt.text(state_log[-1][0], state_log[-1][1], " 终点", va="bottom")
plt.grid(True)
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("三轮阿克曼牵引车+off-axle全挂车 铰接运动学仿真")
plt.legend(loc="upper left")
plt.show()

# ===================== 6. 动画可视化【增加beta实时文字，和第二版对齐】 =====================
fig, ax = plt.subplots(figsize=(11, 7))
ax.set_xlim(-7, 18)
ax.set_ylim(-2, 10)
ax.set_aspect("equal")
ax.grid(True)
ax.set_title("Off-axle全挂车｜三轮阿克曼牵引车运动仿真")

# 初始化多边形
tractor_poly = Polygon(tractor_corners(state_log[0]), closed=True,
                       fc="#7FB3D5", ec="k", lw=1.5)
trailer_rect = Polygon(trailer_corners(state_log[0]), closed=True,
                       fc="#F1948A", ec="k", lw=1.5)
drawbar_rect = Polygon(drawbar_corners(state_log[0]), closed=True,
                       fc="#5D6D7E", ec="k", lw=1.0)
hitch_marker, = ax.plot([], [], "ks", ms=7)
front_wheel_marker, = ax.plot([], [], "ro", ms=6)
trace1, = ax.plot([], [], "b:", lw=1.5, label="牵引车后轴轨迹")
trace2, = ax.plot([], [], "r:", lw=1.5, label="挂车后轴轨迹")

# ============新增beta文本对象，和第二份代码完全一致============
beta_text = ax.text(
    0, 0, "",
    fontsize=18,
    weight="bold",
    ha="center",
    va="top",
    zorder=10
)

ax.legend(loc="upper left")
ax.add_patch(tractor_poly)
ax.add_patch(trailer_rect)
ax.add_patch(drawbar_rect)

def animate(frame):
    s = state_log[frame]
    tractor_poly.set_xy(tractor_corners(s))
    trailer_rect.set_xy(trailer_corners(s))
    drawbar_rect.set_xy(drawbar_corners(s))
    xh, yh = hitch_point(s)
    hitch_marker.set_data([xh], [yh])
    # 更新前轮标记
    xf = s[0] + 0.6 * L1 * np.cos(s[2])
    yf = s[1] + 0.6 * L1 * np.sin(s[2])
    front_wheel_marker.set_data([xf], [yf])
    trace1.set_data(x1_log[:frame], y1_log[:frame])
    trace2.set_data(x2_log[:frame], y2_log[:frame])

    # =================beta文字更新逻辑，完全照搬第二版================
    x_trac, y_trac = s[0], s[1]
    b_deg = beta_log[frame]
    abs_b = abs(b_deg)
    if abs_b >= BETA_WARN_LIMIT_DEG:
        txt_color = "red"
    elif abs_b >= BETA_SOFT_LIMIT_DEG:
        txt_color = "orange"
    else:
        txt_color = "black"
    beta_text.set_text(f"β = {b_deg:.2f}°")
    if x_trac > 8:
        beta_text.set_position((x_trac + 0.55, y_trac))
        beta_text.set_horizontalalignment("left")
    else:
        beta_text.set_position((x_trac, y_trac - 1.2))
        beta_text.set_horizontalalignment("center")
    beta_text.set_color(txt_color)
    # 返回列表带上beta_text
    return tractor_poly, trailer_rect, drawbar_rect, hitch_marker, front_wheel_marker, trace1, trace2, beta_text

# blit=False，和第二版保持一致，避免文字不刷新
ani = FuncAnimation(fig, animate, frames=len(state_log),
                    interval=int(dt*1000), blit=False)
plt.show()
# ani.save("3wheel_tractor_trailer.gif", fps=20)  # 取消注释导出gif

# =========绘制铰接折角时序曲线=========
beta_deg_log = np.array(beta_log)
plt.figure(figsize=(8,5))
plt.plot(t_list, beta_deg_log, label="铰接折角 β", color="#c0392b", linewidth=2)
plt.axhline(y=30, linestyle="--", color="red", label="上限 +30°")
plt.axhline(y=-30, linestyle="--", color="red", label="下限 -30°")
plt.grid(True)
plt.xlabel("时间 t (s)")
plt.ylabel("铰接折角 β (°)")
plt.title("Off‑axle全挂车铰接折角时序曲线｜三轮阿克曼牵引车")
plt.legend()
plt.show()
