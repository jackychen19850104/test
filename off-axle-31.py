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
# ---- 全挂车（full-trailer）连接：每级结构完全一致 ----
# 每一节挂车前面都带一根等长的连接杆(drawbar)，其前端销(hitch)挂在“上一级车体的屁股(车体尾部)”上，
# 与“第一节挂车挂在牵引车屁股上”完全相同。
#   - Lh        : 牵引车后轴 -> 牵引车车体尾部销(=第一节挂车前销P1)
#   - DRAWBAR_LEN: 上一级车体尾部销 -> 本级挂车前端 (连接杆长度，每级相同)
#   - L2        : 本级前销 -> 本级挂车后轴 (后轴取在车体中心，故 = DRAWBAR_LEN + TRAILER_LEN/2)
#   - PIN_TO_PIN: 上一级车体尾部销 -> 本级车体尾部销 = DRAWBAR_LEN + TRAILER_LEN (用于求下一级连接销位置)
Lh = REAR_OVERHANG
DRAWBAR_LEN = 0.8                       # 连接杆长度：上一级车体尾部销 -> 当前挂车前端
DRAWBAR_WID = 0.2                       # 连接杆显示宽度
L2 = DRAWBAR_LEN + TRAILER_LEN/2        # 本级前销 -> 本级后轴
HALF_BODY = TRAILER_LEN / 2             # 车体半长
PIN_TO_PIN = DRAWBAR_LEN + TRAILER_LEN   # 上一级尾部销 -> 本级尾部销

v_max = 2.0
delta_max = np.radians(30)              # 前轮转向角最大 ±30°
dt = 0.05
sim_time = 15
# 和第二版保持一致的阈值，用于文字变色
BETA_SOFT_LIMIT_DEG = 30.0
BETA_WARN_LIMIT_DEG = 32.0
# ===================== 2. 运动学模型【每级带等长drawbar的串联全挂车】 =====================
# 状态 X = [x1, y1, theta1, theta2, theta3, theta4]
# x1,y1: 牵引车【后驱动轴中心】; theta1: 牵引车航向; theta2: 第一节挂车航向; theta3:第二节挂车航向; theta4:第三节挂车航向
# beta1 = theta1 - theta2 牵引车与第一节挂车折角
# beta2 = theta2 - theta3 第一节、第二节挂车之间折角
# beta3 = theta3 - theta4 第二节、第三节挂车之间折角
#
# 推导（递归，适用于任意级）：
#   上一级铰接销 P 的速度 Vp 已知，本级后轴 A = P - L2*(cosθ,sinθ)。
#   刚体约束：A 的速度只能沿本级航向，得
#       dθ = -(Vp_x*sinθ - Vp_y*cosθ) / L2
#       本级后轴线速度 va = Vp_x*cosθ + Vp_y*sinθ
#   下一级的铰接销位于本级【车体尾部】= A - HALF_BODY*(cosθ,sinθ)，
#   其速度 = va*(cosθ,sinθ) + dθ * HALF_BODY*(sinθ,-cosθ)   (刚体上定点速度)
def kinematics_model(state, v, delta):
    """off-axle（插销位于后轴之后）三轮阿克曼牵引车+三节串联全挂车运动学，每一级都带等长drawbar连接杆"""
    x1, y1, th1, th2, th3, th4 = state
    c1, s1 = np.cos(th1), np.sin(th1)
    omega1 = v * np.tan(delta) / L1
    beta1 = th1 - th2
    beta2 = th2 - th3
    beta3 = th3 - th4

    # 牵引车后轴中心速度
    Vx1, Vy1 = v * c1, v * s1
    # 牵引车尾部销 P1 的速度（刚体上定点）
    Vpx = Vx1 + omega1 * Lh * s1
    Vpy = Vy1 - omega1 * Lh * c1

    # 第一节挂车
    dth2 = -(Vpx * np.sin(th2) - Vpy * np.cos(th2)) / L2
    va1 = Vpx * np.cos(th2) + Vpy * np.sin(th2)
    omega2 = dth2

    # 第一节挂车车体尾部销 P2 的速度（定点 = 车尾，距后轴 HALF_BODY）
    Vp2x = va1 * np.cos(th2) + omega2 * HALF_BODY * np.sin(th2)
    Vp2y = va1 * np.sin(th2) - omega2 * HALF_BODY * np.cos(th2)

    # 第二节挂车
    dth3 = -(Vp2x * np.sin(th3) - Vp2y * np.cos(th3)) / L2
    va2 = Vp2x * np.cos(th3) + Vp2y * np.sin(th3)
    omega3 = dth3

    # 第二节挂车车体尾部销 P3 的速度
    Vp3x = va2 * np.cos(th3) + omega3 * HALF_BODY * np.sin(th3)
    Vp3y = va2 * np.sin(th3) - omega3 * HALF_BODY * np.cos(th3)

    # 第三节挂车
    dth4 = -(Vp3x * np.sin(th4) - Vp3y * np.cos(th4)) / L2

    dx1 = Vx1
    dy1 = Vy1
    return np.array([dx1, dy1, omega1, dth2, dth3, dth4])

# ===================== 3. 几何计算 =====================
# 各级连接销（hitch）位置
def hitch_point_1(state):
    """牵引车车体尾部销 P1（=第一节挂车前销）"""
    return (state[0] - Lh * np.cos(state[2]),
            state[1] - Lh * np.sin(state[2]))
def hitch_point_2(state):
    """第一节挂车车体尾部销 P2（=第二节挂车前销）"""
    xh1, yh1 = hitch_point_1(state)
    return (xh1 - PIN_TO_PIN * np.cos(state[3]),
            yh1 - PIN_TO_PIN * np.sin(state[3]))
def hitch_point_3(state):
    """第二节挂车车体尾部销 P3（=第三节挂车前销）"""
    xh2, yh2 = hitch_point_2(state)
    return (xh2 - PIN_TO_PIN * np.cos(state[4]),
            yh2 - PIN_TO_PIN * np.sin(state[4]))
# 各级后轴（取在车体中心）
def trailer1_axle(state):
    xh1, yh1 = hitch_point_1(state)
    return (xh1 - L2 * np.cos(state[3]), yh1 - L2 * np.sin(state[3]))
def trailer2_axle(state):
    xh2, yh2 = hitch_point_2(state)
    return (xh2 - L2 * np.cos(state[4]), yh2 - L2 * np.sin(state[4]))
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

# =========三轮牵引车轮廓函数，适配单前轮+双后轮几何包络=========
def tractor_corners(state):
    x1, y1, th1, _, _, _ = state
    c, s = np.cos(th1), np.sin(th1)
    body_rear = -REAR_OVERHANG
    body_front = L1 - 0.12
    half_w = TRACTOR_WID / 2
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

# 每节挂车：前销为上一级车体尾部，车体中心 = 前销 - L2*航向（后轴在中心）
def trailer1_corners(state):
    return rect_corners(hitch_point_1(state), state[3],
                        TRAILER_LEN, TRAILER_WID, -(DRAWBAR_LEN + TRAILER_LEN/2))
def trailer2_corners(state):
    return rect_corners(hitch_point_2(state), state[4],
                        TRAILER_LEN, TRAILER_WID, -(DRAWBAR_LEN + TRAILER_LEN/2))
def trailer3_corners(state):
    return rect_corners(hitch_point_3(state), state[5],
                        TRAILER_LEN, TRAILER_WID, -(DRAWBAR_LEN + TRAILER_LEN/2))
# 每节挂车前面的连接杆：从上一级车体尾部销 向后延伸 DRAWBAR_LEN 到本级挂车前端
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
    """绘制三轮牵引车、连接杆、三节挂车、铰接插销，每一级挂车前端都带一根同样长度drawbar，挂在一级车体尾部"""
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
# 各级连接销与后轴（与几何函数一致）
xh1_log = x1_log - Lh * np.cos(th1_log)
yh1_log = y1_log - Lh * np.sin(th1_log)
xh2_log = xh1_log - L2 * np.cos(th2_log)                       # 挂车1后轴
yh2_log = yh1_log - L2 * np.sin(th2_log)
xh2pin_log = xh1_log - PIN_TO_PIN * np.cos(th2_log)            # 挂车1车体尾部销 = 挂车2前销
yh2pin_log = yh1_log - PIN_TO_PIN * np.sin(th2_log)
xh3_log = xh2pin_log - L2 * np.cos(th3_log)                    # 挂车2后轴
yh3_log = yh2pin_log - L2 * np.sin(th3_log)
xh3pin_log = xh2pin_log - PIN_TO_PIN * np.cos(th3_log)         # 挂车2车体尾部销 = 挂车3前销
yh3pin_log = yh2pin_log - PIN_TO_PIN * np.sin(th3_log)
x3_log = xh3pin_log - L2 * np.cos(th4_log)                     # 挂车3后轴
y3_log = yh3pin_log - L2 * np.sin(th4_log)

# ===================== 5. 轨迹图 =====================
plt.figure(figsize=(9, 7))
plt.plot(x1_log, y1_log, "b", label="牵引车后驱动轴轨迹", lw=2)
plt.plot(xh2_log, yh2_log, "r", label="挂车1后轴轨迹", lw=2)
plt.plot(xh3_log, yh3_log, "g", label="挂车2后轴轨迹", lw=2)
plt.plot(x3_log, y3_log, color="orange", label="挂车3后轴轨迹", lw=2)
ax1 = plt.gca()
ax1.set_aspect("equal")
draw_bodies(ax1, state_log[0], alpha=0.4)   # 起始姿态（半透明）
draw_bodies(ax1, state_log[-1])             # 结束姿态
plt.text(state_log[0][0], state_log[0][1], " 起点", va="bottom")
plt.text(state_log[-1][0], state_log[-1][1], " 终点", va="bottom")
plt.grid(True)
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("三轮阿克曼牵引车+off-axle三节串联全挂车 铰接运动学仿真（每级带等长连接杆，挂在一级车体尾部）")
plt.legend(loc="upper left")
plt.show()

# ===================== 6. 动画可视化【增加多组beta实时文字】 =====================
fig, ax = plt.subplots(figsize=(11, 7))
ax.set_xlim(-7, 22)
ax.set_ylim(-2, 12)
ax.set_aspect("equal")
ax.grid(True)
ax.set_title("Off-axle三节挂车｜三轮阿克曼牵引车运动仿真，逐级drawbar挂在一级车体尾部")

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
trace4, = ax.plot([], [], color="orange", linestyle=":", lw=1.5, label="挂车3后轴轨迹")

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
# ani.save("3wheel_tractor_3trailer_correct_drawbar.gif", fps=20)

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
plt.title("Off‑axle三节串联挂车｜三级铰接折角时序曲线（每级带drawbar连接杆，挂在一级车体尾部）")
plt.legend()
plt.show()
