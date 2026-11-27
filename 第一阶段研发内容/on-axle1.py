import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation  # 动画工具：把每帧仿真连起来动态播放
from matplotlib.patches import Polygon  # 多边形补丁，用来画矩形车体
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 黑体，Windows自带
plt.rcParams["axes.unicode_minus"] = False  # 解决负号'-'显示成方框问题

####on-axle同轴铰接牵引车+挂车运动学仿真（矩形车体版）####

# ===================== 1. 车辆参数 3T=====================
TRACTOR_LEN, TRACTOR_WID = 1.82, 1.06   # 牵引车矩形：长1.82m x 宽1.06m
TRAILER_LEN, TRAILER_WID = 2.5, 1.3   # 挂车矩形：长2.5m x 宽1.3m

REAR_OVERHANG = 0.45   # 牵引车后轴到车尾距离
L1 = 0.91              # 牵引车轴距

# ---- 全挂车（full-trailer）连接：插销固定在牵引车车尾 ----
Lh = REAR_OVERHANG    # 后轴 -> 插销（插销就在车尾正后方）= 0.9m
DRAWBAR_LEN = 0.8     # 连接杆长度：插销 -> 挂车前端 = 1m
DRAWBAR_WID = 0.2     # 连接杆显示宽度（方便辨识）
L2 = DRAWBAR_LEN + TRAILER_LEN/2  # 插销 -> 挂车后轴 

v_max = 2.0   #目前牵引车的速度是多少？
delta_max = np.radians(30)  #喇叭口±45度，安全限制30°
dt = 0.05
sim_time = 15

# ===================== 2. 状态定义与运动学模型 =====================
# 状态向量 X = [x1, y1, theta1, theta2]
# x1,y1:牵引车后轴中心坐标（on-axle时也就是铰接点/插销坐标）
# theta1:牵引车航向角(rad)
# theta2:挂车航向角(rad)
# 铰链夹角 beta = theta1 - theta2 （牵引车与挂车之间的折角）

def kinematics_model(state, v, delta):
    """
    on-axle同轴铰接运动学微分方程
    state: [x1,y1,theta1,theta2]
    v: 牵引车后轴（铰接点）线速度
    delta: 牵引车前轮转向角 rad
    return: dstate/dt
    """
    x1, y1, th1, th2 = state
    beta = th1 - th2

    # 牵引车运动学（自行车模型）
    dx1 = v * np.cos(th1)          # 铰接点X方向速度
    dy1 = v * np.sin(th1)          # 铰接点Y方向速度
    dth1 = v * np.tan(delta) / L1  # 阿克曼转向：航向角速度 = v*tan(delta)/L1

    # --------挂车运动学（on-axle同轴铰接）--------
    # 铰接点在后轴正上方，无附加速度项，挂车转动仅由折角beta驱动
    dth2 = (v / L2) * np.sin(beta)
    return np.array([dx1, dy1, dth1, dth2])

# ===================== 3. 几何计算（矩形车体） =====================
def rect_corners(ref, heading, length, width, offset):
    """矩形车体4个角点。offset: 车体中心沿航向相对参考点的偏移"""
    cx = ref[0] + offset * np.cos(heading)
    cy = ref[1] + offset * np.sin(heading)
    c, s = np.cos(heading), np.sin(heading)
    hl, hw = length / 2, width / 2
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    R = np.array([[c, -s], [s, c]])  # 旋转矩阵
    return local @ R.T + np.array([cx, cy])

def tractor_corners(state):
    """牵引车矩形角点（参考点=后轴，车体中心在后轴前方0.6m）"""
    return rect_corners((state[0], state[1]), state[2],
                        TRACTOR_LEN, TRACTOR_WID, TRACTOR_LEN/2 - REAR_OVERHANG)

def drawbar_corners(state):
    """挂车前部连接杆矩形：从插销沿挂车航向延伸2m到挂车前端"""
    return rect_corners((state[0], state[1]), state[3],
                        DRAWBAR_LEN, DRAWBAR_WID, -DRAWBAR_LEN/2)

def trailer_corners(state):
    """挂车矩形角点（前端在插销后方2m处，车体再向后延伸3m）"""
    return rect_corners((state[0], state[1]), state[3],
                        TRAILER_LEN, TRAILER_WID, -(DRAWBAR_LEN + TRAILER_LEN/2))

def draw_bodies(ax, state, alpha=1.0):
    """画连接杆 + 两个矩形车体 + 插销标记（后轴正上方）"""
    ax.add_patch(Polygon(drawbar_corners(state), closed=True,
                         fc="#5D6D7E", ec="k", lw=1.0, alpha=alpha))
    ax.add_patch(Polygon(tractor_corners(state), closed=True,
                         fc="#7FB3D5", ec="k", lw=1.5, alpha=alpha))
    ax.add_patch(Polygon(trailer_corners(state), closed=True,
                         fc="#F1948A", ec="k", lw=1.5, alpha=alpha))
    ax.plot(state[0], state[1], "ks", ms=7, zorder=5)

# ===================== 4. 仿真初始化 =====================
t_list = np.arange(0, sim_time, dt)  # 时间数组：0~15s，间隔0.05s
state = np.array([0.0, 0.0, 0.0, 0.0])  # 初始状态：原点，全部朝前
state_log = []  # 保存每一步仿真状态，画图和动画用

# 控制输入：先直行5秒，之后持续打12度转向（观察挂车甩尾）
u_v = np.full_like(t_list, 1.0)       # 全程恒速1m/s
u_delta = np.zeros_like(t_list)       # 初始转向角全0，直行
turn_start_idx = int(5 / dt)          # 第100步开始转向
u_delta[turn_start_idx:] = np.radians(12)

# 仿真循环（欧拉积分）
for i, t in enumerate(t_list):
    v = u_v[i]
    delta = np.clip(u_delta[i], -delta_max, delta_max)  # 转向角限幅±30度
    d_state = kinematics_model(state, v, delta)
    state = state + d_state * dt    # 新状态 = 旧状态 + 变化率×dt
    state_log.append(state.copy())
state_log = np.array(state_log)

x1_log = state_log[:,0]   # 牵引车后轴（铰接点）X
y1_log = state_log[:,1]   # 牵引车后轴（铰接点）Y
th1_log = state_log[:,2]  # 牵引车航向
th2_log = state_log[:,3]  # 挂车航向

# 挂车后轮轨迹：铰接点沿挂车航向后退L2
x2_log = x1_log - L2 * np.cos(th2_log)
y2_log = y1_log - L2 * np.sin(th2_log)

# ===================== 5. 绘图：轨迹 =====================
plt.figure(figsize=(9,7))
plt.plot(x1_log, y1_log, "b", label="牵引车铰接点轨迹", linewidth=2)
plt.plot(x2_log, y2_log, "r", label="挂车后轮轨迹", linewidth=2)

ax1 = plt.gca()
ax1.set_aspect("equal")  # XY等比例，圆弧不变形
draw_bodies(ax1, state_log[0], alpha=0.4)  # 起始姿态（半透明）
draw_bodies(ax1, state_log[-1])            # 结束姿态
plt.text(state_log[0][0], state_log[0][1], " 起点", va="bottom")
plt.text(state_log[-1][0], state_log[-1][1], " 终点", va="bottom")

plt.grid(True)
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("牵引车+1节挂车 on-axle同轴铰接运动学仿真（矩形车体3x2m）")
plt.legend(loc="upper left")
plt.show()

# ===================== 6. 动画可视化 =====================
fig, ax = plt.subplots(figsize=(11,7))
ax.set_xlim(-7, 18)
ax.set_ylim(-7, 7)
ax.set_aspect("equal")
ax.grid(True)
ax.set_title("矩形车体 on-axle 铰接AGV运动仿真")

# 预创建补丁对象 + 插销标记 + 轨迹虚线，animate里只更新坐标
tractor_rect = Polygon(tractor_corners(state_log[0]), closed=True,
                       fc="#7FB3D5", ec="k", lw=1.5, label="牵引车")
trailer_rect = Polygon(trailer_corners(state_log[0]), closed=True,
                       fc="#F1948A", ec="k", lw=1.5, label="挂车")
drawbar_rect = Polygon(drawbar_corners(state_log[0]), closed=True,
                       fc="#5D6D7E", ec="k", lw=1.0)   # 2m连接杆
hitch_marker, = ax.plot([], [], "ks", ms=7)
trace_tractor, = ax.plot([], [], "b:", lw=1.5, label="铰接点轨迹")
trace_trailer, = ax.plot([], [], "r:", lw=1.5, label="挂车后轮轨迹")
ax.legend(loc="upper left")
ax.add_patch(tractor_rect)
ax.add_patch(trailer_rect)
ax.add_patch(drawbar_rect)

def animate(frame):
    s = state_log[frame]
    tractor_rect.set_xy(tractor_corners(s))   # 更新牵引车矩形
    trailer_rect.set_xy(trailer_corners(s))   # 更新挂车矩形
    drawbar_rect.set_xy(drawbar_corners(s))   # 更新连接杆矩形
    hitch_marker.set_data([s[0]], [s[1]])     # 插销在后轴正上方
    trace_tractor.set_data(x1_log[:frame], y1_log[:frame])
    trace_trailer.set_data(x2_log[:frame], y2_log[:frame])
    return tractor_rect, trailer_rect, drawbar_rect, hitch_marker, trace_tractor, trace_trailer

ani = FuncAnimation(fig, animate, frames=len(state_log),
                    interval=int(dt*1000), blit=True)
plt.show()
# ani.save("tractor_trailer_onaxle.gif", fps=20)  # 取消注释可保存gif
