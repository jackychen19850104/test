import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon
#########off-axle（非同轴铰接）三轮阿克曼牵引车 + 三节串联全挂车 N=3########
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
# 状态 X = [x1, y1, theta1, theta2, theta3, theta4]
# x1,y1: 牵引车【后驱动轴中心】; theta1: 牵引车航向; theta2: 第一节挂车航向; theta3:第二节挂车航向; theta4:第三节挂车航向
# beta1 = theta1 - theta2 牵引车与第一节挂车折角
# beta2 = theta2 - theta3 第一节、第二节挂车之间折角
# beta3 = theta3 - theta4 第二节、第三节挂车之间折角
# v：牵引车后轴中心点的前进线速度；delta：前轮转向角
# L1：牵引车轴距（前转向轮→后驱动轮）；Lh：后轴 → 铰接插销的距离（off-axle关键参数）
# L2：相邻铰接插销 -> 该挂车后轴的距离
def kinematics_model(state, v, delta):
    """off-axle（插销位于后轴之后）三轮阿克曼牵引车+三节串联全挂车运动学"""
    x1, y1, th1, th2, th3, th4 = state
    beta1 = th1 - th2
    beta2 = th2 - th3
    beta3 = th3 - th4
    dx1 = v * np.cos(th1)
    dy1 = v * np.sin(th1)
    dth1 = v * np.tan(delta) / L1 
    dth2 = (v * np.sin(beta1) - Lh * dth1 * np.cos(beta1)) / L2 
    v2 = L2 * dth2 + v * np.cos(beta1) - Lh * dth1 * np.sin(beta1)
    dth3 = (v2 * np.sin(beta2)) / L2
    v3 = L2 * dth3 + v2 * np.cos(beta2)
    dth4 = (v3 * np.sin(beta3)) / L2
    return np.array([dx1, dy1, dth1, dth2, dth3, dth4])

# ===================== 3. 几何计算 =====================
def hitch_point_1(state):
    return (state[0] - Lh * np.cos(state[2]),
            state[1] - Lh * np.sin(state[2]))
def hitch_point_2(state):
    xh1, yh1 = hitch_point_1(state)
    return (xh1 - L2 * np.cos(state[3]), yh1 - L2 * np.sin(state[3]))
def hitch_point_3(state):
    xh2, yh2 = hitch_point_2(state)
    return (xh2 - L2 * np.cos(state[4]), yh2 - L2 * np.sin(state[4]))
def trailer1_axle(state):
    return hitch_point_2(state)
def trailer2_axle(state):
    return hitch_point_3(state)
def trailer3_axle(state):
    xh3, yh3 = hitch_point_3(state)
    return (xh3 - L2 * np.cos(state[5]), yh3 - L2 * np.sin(state[5]))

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
    x1, y1, th1, _, _, _ = state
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


def trailer1_corners(state):
    return rect_corners(hitch_point_1(state), state[3],
                        TRAILER_LEN, TRAILER_WID, -(DRAWBAR_LEN + TRAILER_LEN/2))
def trailer2_corners(state):
    return rect_corners(hitch_point_2(state), state[4],
                        TRAILER_LEN, TRAILER_WID, -(DRAWBAR_LEN + TRAILER_LEN/2))
def trailer3_corners(state):
    return rect_corners(hitch_point_3(state), state[5],
                        TRAILER_LEN, TRAILER_WID, -(DRAWBAR_LEN + TRAILER_LEN/2))
def drawbar1_corners(state):
    return rect_corners(hitch_point_1(state), state[3],
                        DRAWBAR_LEN, DRAWBAR_WID, -DRAWBAR_LEN/2)
def drawbar2_corners(state):
    return rect_corners(hitch_point_2(state), state[4],
                        DRAWBAR_LEN, DRAWBAR_WID, -DRAWBAR_LEN/2)
def drawbar3_corners(state):
    return rect_corners(hitch_point_3(state), state[5],
                        DRAWBAR_LEN, DRAWBAR_WID, -DRAWBAR_LEN/2)

def draw_bodies(ax, state, alpha=1.0):
    """绘制三轮牵引车、连接杆、三节挂车、铰接插销"""
    tractor_poly = Polygon(tractor_corners(state), closed=True,
                           fc="#7FB3D5", ec="k", lw=1.5, alpha=alpha)
    ax.add_patch(tractor_poly)
    ax.add_patch(Polygon(drawbar1_corners(state), closed=True,
                         fc="#5D6D7E", ec="k", lw=1.0, alpha=alpha))
    ax.add_patch(Polygon(trailer1_corners(state), closed=True,
                         fc="#F1948A", ec="k", lw=1.5, alpha=alpha))
    ax.add_patch(Polygon(drawbar2_corners(state), closed=True,
                         fc="#5D6D7E", ec="k", lw=1.0, alpha=alpha))
    ax.add_patch(Polygon(trailer2_corners(state), closed=True,
                         fc="#ABEBC6", ec="k", lw=1.5, alpha=alpha))
    ax.add_patch(Polygon(drawbar3_corners(state), closed=True,
                         fc="#5D6D7E", ec="k", lw=1.0, alpha=alpha))
    ax.add_patch(Polygon(trailer3_corners(state), closed=True,
                         fc="#F8C471", ec="k", lw=1.5, alpha=alpha))
    xh1, yh1 = hitch_point_1(state)
    xh2, yh2 = hitch_point_2(state)
    xh3, yh3 = hitch_point_3(state)
    ax.plot(xh1, yh1, "ks", ms=7, zorder=5)
    ax.plot(xh2, yh2, "ks", ms=7, zorder=5)
    ax.plot(xh3, yh3, "ks", ms=7, zorder=5)
    x_front = state[0] + 0.6 * L1 * np.cos(state[2])
    y_front = state[1] + 0.6 * L1 * np.sin(state[2])
    ax.plot(x_front, y_front, "ro", ms=8, zorder=5)

# ===================== 4. 仿真 =====================
t_list = np.arange(0, sim_time, dt)
state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
state_log = []
beta1_log = []
beta2_log = []
beta3_log = []
u_v = np.full_like(t_list, 1.0)        # 恒速1m/s
u_delta = np.zeros_like(t_list)
u_delta[int(5/dt):] = np.radians(12)    # 5秒后前轮打12°转向

for i, t in enumerate(t_list):
    v = u_v[i]
    delta = np.clip(u_delta[i], -delta_max, delta_max)
    state = state + kinematics_model(state, v, delta) * dt
    
    beta1 = state[2] - state[3]
    beta2 = state[3] - state[4]
    beta3 = state[4] - state[5]
    beta1_deg = np.degrees(beta1)
    beta2_deg = np.degrees(beta2)
    beta3_deg = np.degrees(beta3)
    beta_limit = 30.0
    if abs(beta1_deg) > beta_limit:
        print(f"【警告Jackknife风险】t={t:.2f}s，beta1={beta1_deg:.2f}°，超过限值{beta_limit}°")
    if abs(beta2_deg) > beta_limit:
        print(f"【警告Jackknife风险】t={t:.2f}s，beta2={beta2_deg:.2f}°，超过限值{beta_limit}°")
    if abs(beta3_deg) > beta_limit:
        print(f"【警告Jackknife风险】t={t:.2f}s，beta3={beta3_deg:.2f}°，超过限值{beta_limit}°")
    
    state_log.append(state.copy())
    beta1_log.append(beta1_deg)
    beta2_log.append(beta2_deg)
    beta3_log.append(beta3_deg)
state_log = np.array(state_log)
x1_log, y1_log = state_log[:, 0], state_log[:, 1]
th1_log, th2_log, th3_log, th4_log = state_log[:, 2], state_log[:, 3], state_log[:, 4], state_log[:, 5]
xh1_log = x1_log - Lh * np.cos(th1_log)
yh1_log = y1_log - Lh * np.sin(th1_log)
xh2_log = xh1_log - L2 * np.cos(th2_log)
yh2_log = yh1_log - L2 * np.sin(th2_log)
xh3_log = xh2_log - L2 * np.cos(th3_log)
yh3_log = yh2_log - L2 * np.sin(th3_log)
x3_log = xh3_log - L2 * np.cos(th4_log)
y3_log = yh3_log - L2 * np.sin(th4_log)

# ===================== 5. 轨迹图 =====================
plt.figure(figsize=(9, 7))
plt.plot(x1_log, y1_log, "b", label="牵引车后驱动轴轨迹", lw=2)
plt.plot(xh2_log, yh2_log, "r", label="挂车1后轴轨迹", lw=2)
plt.plot(xh3_log, yh3_log, "g", label="挂车2后轴轨迹", lw=2)
plt.plot(x3_log, y3_log, "orange", label="挂车3后轴轨迹", lw=2)
ax1 = plt.gca()
ax1.set_aspect("equal")
draw_bodies(ax1, state_log[0], alpha=0.4)   # 起始姿态（半透明）
draw_bodies(ax1, state_log[-1])             # 结束姿态
plt.text(state_log[0][0], state_log[0][1], " 起点", va="bottom")
plt.text(state_log[-1][0], state_log[-1][1], " 终点", va="bottom")
plt.grid(True)
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("三轮阿克曼牵引车+off-axle三节串联全挂车 铰接运动学仿真")
plt.legend(loc="upper left")
plt.show()

# ===================== 6. 动画可视化【增加多组beta实时文字，和第二版对齐】 =====================
fig, ax = plt.subplots(figsize=(11, 7))
ax.set_xlim(-7, 22)
ax.set_ylim(-2, 12)
ax.set_aspect("equal")
ax.grid(True)
ax.set_title("Off-axle三节挂车｜三轮阿克曼牵引车运动仿真")

tractor_poly = Polygon(tractor_corners(state_log[0]), closed=True,
                       fc="#7FB3D5", ec="k", lw=1.5)
trailer1_rect = Polygon(trailer1_corners(state_log[0]), closed=True,
                        fc="#F1948A", ec="k", lw=1.5)
trailer2_rect = Polygon(trailer2_corners(state_log[0]), closed=True,
                        fc="#ABEBC6", ec="k", lw=1.5)
trailer3_rect = Polygon(trailer3_corners(state_log[0]), closed=True,
                        fc="#F8C471", ec="k", lw=1.5)
drawbar1_rect = Polygon(drawbar1_corners(state_log[0]), closed=True,
                        fc="#5D6D7E", ec="k", lw=1.0)
drawbar2_rect = Polygon(drawbar2_corners(state_log[0]), closed=True,
                        fc="#5D6D7E", ec="k", lw=1.0)
drawbar3_rect = Polygon(drawbar3_corners(state_log[0]), closed=True,
                        fc="#5D6D7E", ec="k", lw=1.0)
hitch1_marker, = ax.plot([], [], "ks", ms=7)
hitch2_marker, = ax.plot([], [], "ks", ms=7)
hitch3_marker, = ax.plot([], [], "ks", ms=7)
front_wheel_marker, = ax.plot([], [], "ro", ms=6)
trace1, = ax.plot([], [], "b:", lw=1.5, label="牵引车后轴轨迹")
trace2, = ax.plot([], [], "r:", lw=1.5, label="挂车1后轴轨迹")
trace3, = ax.plot([], [], "g:", lw=1.5, label="挂车2后轴轨迹")
trace4, = ax.plot([], [], "orange:", lw=1.5, label="挂车3后轴轨迹")

beta1_text = ax.text(0, 0, "", fontsize=14, weight="bold", ha="center", va="top", zorder=10)
beta2_text = ax.text(0, 0, "", fontsize=14, weight="bold", ha="center", va="top", zorder=10)
beta3_text = ax.text(0, 0, "", fontsize=14, weight="bold", ha="center", va="top", zorder=10)

ax.legend(loc="upper left")
ax.add_patch(tractor_poly)
ax.add_patch(trailer1_rect)
ax.add_patch(trailer2_rect)
ax.add_patch(trailer3_rect)
ax.add_patch(drawbar1_rect)
ax.add_patch(drawbar2_rect)
ax.add_patch(drawbar3_rect)

def animate(frame):
    s = state_log[frame]
    tractor_poly.set_xy(tractor_corners(s))
    trailer1_rect.set_xy(trailer1_corners(s))
    trailer2_rect.set_xy(trailer2_corners(s))
    trailer3_rect.set_xy(trailer3_corners(s))
    drawbar1_rect.set_xy(drawbar1_corners(s))
    drawbar2_rect.set_xy(drawbar2_corners(s))
    drawbar3_rect.set_xy(drawbar3_corners(s))
    xh1, yh1 = hitch_point_1(s)
    xh2, yh2 = hitch_point_2(s)
    xh3, yh3 = hitch_point_3(s)
    hitch1_marker.set_data([xh1], [yh1])
    hitch2_marker.set_data([xh2], [yh2])
    hitch3_marker.set_data([xh3], [yh3])
    xf = s[0] + 0.6 * L1 * np.cos(s[2])
    yf = s[1] + 0.6 * L1 * np.sin(s[2])
    front_wheel_marker.set_data([xf], [yf])
    trace1.set_data(x1_log[:frame], y1_log[:frame])
    trace2.set_data(xh2_log[:frame], yh2_log[:frame])
    trace3.set_data(xh3_log[:frame], yh3_log[:frame])
    trace4.set_data(x3_log[:frame], y3_log[:frame])

    b1_deg = beta1_log[frame]
    b2_deg = beta2_log[frame]
    b3_deg = beta3_log[frame]
    def get_color(b_val):
        absb = abs(b_val)
        if absb >= BETA_WARN_LIMIT_DEG:
            return "red"
        elif absb >= BETA_SOFT_LIMIT_DEG:
            return "orange"
        else:
            return "black"
    beta1_text.set_text(f"β1 = {b1_deg:.2f}°")
    beta1_text.set_position((xh1+0.3, yh1+0.4))
    beta1_text.set_color(get_color(b1_deg))
    beta2_text.set_text(f"β2 = {b2_deg:.2f}°")
    beta2_text.set_position((xh2+0.3, yh2+0.4))
    beta2_text.set_color(get_color(b2_deg))
    beta3_text.set_text(f"β3 = {b3_deg:.2f}°")
    beta3_text.set_position((xh3+0.3, yh3+0.4))
    beta3_text.set_color(get_color(b3_deg))
    return tractor_poly, trailer1_rect, trailer2_rect, trailer3_rect, drawbar1_rect, drawbar2_rect, drawbar3_rect, hitch1_marker, hitch2_marker, hitch3_marker, front_wheel_marker, trace1, trace2, trace3, trace4, beta1_text, beta2_text, beta3_text

ani = FuncAnimation(fig, animate, frames=len(state_log),
                    interval=int(dt*1000), blit=False)
plt.show()
# ani.save("3wheel_tractor_3trailer.gif", fps=20)

# =========绘制三组铰接折角时序曲线=========
plt.figure(figsize=(9,6))
plt.plot(t_list, beta1_log, label="β1（车头-挂车1）", color="#c0392b", linewidth=2)
plt.plot(t_list, beta2_log, label="β2（挂车1-挂车2）", color="#27ae60", linewidth=2)
plt.plot(t_list, beta3_log, label="β3（挂车2-挂车3）", color="#f39c12", linewidth=2)
plt.axhline(y=30, linestyle="--", color="red")
plt.axhline(y=-30, linestyle="--", color="red")
plt.grid(True)
plt.xlabel("时间 t (s)")
plt.ylabel("铰接折角 β (°)")
plt.title("Off‑axle三节串联挂车｜三级铰接折角时序曲线")
plt.legend()
plt.show()
