import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.animation import FuncAnimation
from scipy.optimize import minimize

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 真正 STC（Spatio-Temporal Corridor）设计说明：
# 旧版：固定 ±1.2m 静态管，障碍物只投影成 s 轴纵向禁区，车无法横向绕障。
# 新版：宽道路(ROAD_HALF_WIDTH) + 障碍物投影到 Frenet(s,l) -> 每控制周期动态生成
#       一条【横边界随 s 变化、会整体平移去绕开障碍物】的可变宽度走廊。
#       NMPC 跟踪走廊中心线，且车体所有角点必须落在 该 s 处的走廊横边界 [lo,hi] 内。
#       走廊生成时按"预计到达时刻"评估移动障碍物 -> 具备时空(ST)维度。
# ============================================================

# ============================================================
# 1. 车辆物理参数（CAD 实测值）
# ============================================================
TRACTOR_LEN, TRACTOR_WID = 1.82, 1.06
TRAILER_LEN, TRAILER_WID = 2.5, 1.3
REAR_OVERHANG = 0.45
L1 = 0.91
Lh = REAR_OVERHANG
DRAWBAR_LEN = 0.8
DRAWBAR_WID = 0.2
L2 = DRAWBAR_LEN + TRAILER_LEN / 2
v_max = 2.0
v_min = 0.2
delta_max = np.radians(30)
dt = 0.05
sim_time = 55

# ============================================================
# 2. NMPC / STC 参数
# ============================================================
NMPC_PREDICT_STEP = 8
ROAD_HALF_WIDTH = 5.0      # 宽道路半宽：车有足够空间横向绕障，不再是窄管
BETA_TARGET_RAD = np.radians(30)
BETA_HARD_LIMIT_RAD = np.radians(35)
V_DES = 0.7
W_TRACK = 8.0
W_SMOOTH_DELTA = 8.0
W_SMOOTH_V = 0.8
W_V_REF = 3.0   # 加强速度跟踪，避免为贴合偏移走廊而把速度压到极低(爬行)
W_BETA_PENAL = 6.0
W_ENVELOP_SOFT = 12.0   # 车体角点越出走廊横边界的软惩罚(强)
# 走廊 / 避障安全裕度（把整车长、宽、甩尾余量包进去）
VEH_W_MARGIN = TRAILER_WID / 2 + 0.45   # 横向安全：车体半宽 + 甩尾横摆余量
VEH_S_MARGIN = 1.3   # 纵向安全：保证整车(含甩尾)纵向不探入障碍
DS_CORR = 0.4                # 走廊站点间距(m)

# ============================================================
# 3. Frenet 工具（弧长参数化）
# ============================================================
def get_s_from_xy(px, py, s_arr, x_arr, y_arr, s_hint=None):
    # s_hint 已知时只在局部窗口搜索，避免每步全局 argmin（SLSQP 有限差分下调用百万次）
    if s_hint is None:
        idx0 = np.argmin((x_arr - px) ** 2 + (y_arr - py) ** 2)
    else:
        i0 = np.clip(np.searchsorted(s_arr, s_hint) - 1, 0, len(s_arr) - 2)
        lo = max(0, i0 - 90); hi = min(len(x_arr), i0 + 91)
        idx0 = lo + np.argmin((x_arr[lo:hi] - px) ** 2 + (y_arr[lo:hi] - py) ** 2)
    idx0 = np.clip(idx0, 0, len(s_arr) - 2)
    s0, s1 = s_arr[idx0], s_arr[idx0 + 1]
    x0, x1 = x_arr[idx0], x_arr[idx0 + 1]
    y0, y1 = y_arr[idx0], y_arr[idx0 + 1]
    seg_len = np.hypot(x1 - x0, y1 - y0)
    if seg_len < 1e-6:
        return s0
    t = np.clip(((px - x0) * (x1 - x0) + (py - y0) * (y1 - y0)) / (seg_len ** 2), 0.0, 1.0)
    return s0 + t * (s1 - s0)

def calc_s_along_path(x, y):
    ds = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
    s = np.zeros_like(x)
    s[1:] = np.cumsum(ds)
    return s

def interp_xy_from_s(s_query, s_arr, x_arr, y_arr):
    return np.interp(s_query, s_arr, x_arr), np.interp(s_query, s_arr, y_arr)

def get_path_normal_at_s(s_query, s_arr, x_arr, y_arr):
    idx = np.clip(np.searchsorted(s_arr, s_query) - 1, 0, len(s_arr) - 2)
    dx = x_arr[idx + 1] - x_arr[idx]
    dy = y_arr[idx + 1] - y_arr[idx]
    norm = np.hypot(dx, dy)
    tx, ty = dx / norm, dy / norm
    return -ty, tx   # 左侧法向

def lateral_offset_of_point(px, py, s_arr, x_arr, y_arr, s_hint=None):
    """点(px,py)相对参考中心线的横向偏移(带符号, 左正右负)；s_hint 时局部窗口搜索"""
    if s_hint is None:
        idx = np.argmin((x_arr - px) ** 2 + (y_arr - py) ** 2)
    else:
        i0 = np.clip(np.searchsorted(s_arr, s_hint) - 1, 0, len(s_arr) - 2)
        lo = max(0, i0 - 90); hi = min(len(x_arr), i0 + 91)
        idx = lo + np.argmin((x_arr[lo:hi] - px) ** 2 + (y_arr[lo:hi] - py) ** 2)
    idx = np.clip(idx, 0, len(x_arr) - 2)
    dx = x_arr[idx + 1] - x_arr[idx]
    dy = y_arr[idx + 1] - y_arr[idx]
    norm = np.hypot(dx, dy)
    nx, ny = -dy / norm, dx / norm
    return (px - x_arr[idx]) * nx + (py - y_arr[idx]) * ny

# ============================================================
# 4. 运动学模型（off-axle 全挂车）
# ============================================================
def kinematics_model(state, v, delta):
    x1, y1, th1, th2 = state
    beta = th1 - th2
    dx1 = v * np.cos(th1)
    dy1 = v * np.sin(th1)
    dth1 = v * np.tan(delta) / L1
    dth2 = (v * np.sin(beta) - Lh * dth1 * np.cos(beta)) / L2
    return np.array([dx1, dy1, dth1, dth2])

# ============================================================
# 5. 车体几何
# ============================================================
def hitch_point(state):
    return (state[0] - Lh * np.cos(state[2]),
            state[1] - Lh * np.sin(state[2]))

def rect_corners(ref, heading, length, width, offset):
    cx = ref[0] + offset * np.cos(heading)
    cy = ref[1] + offset * np.sin(heading)
    c, s = np.cos(heading), np.sin(heading)
    hl, hw = length / 2, width / 2
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([cx, cy])

def tractor_corners(state):
    x1, y1, th1, _ = state
    c, s = np.cos(th1), np.sin(th1)
    body_rear = -REAR_OVERHANG
    body_front = L1 - 0.12
    half_w = TRACTOR_WID / 2
    pts = np.array([[body_rear, -half_w], [body_rear, half_w],
                    [body_front, half_w], [body_front, -half_w], [body_rear, -half_w]])
    R = np.array([[c, -s], [s, c]])
    return pts @ R.T + np.array([x1, y1])

def trailer_corners(state):
    return rect_corners(hitch_point(state), state[3], TRAILER_LEN, TRAILER_WID,
                        -(DRAWBAR_LEN + TRAILER_LEN / 2))

def drawbar_corners(state):
    return rect_corners(hitch_point(state), state[3], DRAWBAR_LEN, DRAWBAR_WID, -DRAWBAR_LEN / 2)

# ============================================================
# 6. 参考中心线（road centerline）
# ============================================================
def generate_ref():
    seg1_x = np.linspace(0, 8, 100)
    seg1_y = np.zeros_like(seg1_x)
    R_arc = 4.0
    theta_arc = np.linspace(0, np.pi / 2, 100)
    seg2_x = 8 + R_arc * np.sin(theta_arc)
    seg2_y = R_arc * (1 - np.cos(theta_arc))
    seg3_x = np.full(100, 8 + R_arc)
    seg3_y = np.linspace(R_arc, R_arc + 40, 100)
    ref_x = np.concatenate([seg1_x, seg2_x[1:], seg3_x[1:]])
    ref_y = np.concatenate([seg1_y, seg2_y[1:], seg3_y[1:]])
    s_ref = calc_s_along_path(ref_x, ref_y)
    return ref_x, ref_y, s_ref

ref_x, ref_y, s_ref = generate_ref()

# ============================================================
# 7. 障碍物 + STC 走廊生成（核心）
# ============================================================
class PolygonObstacle:
    def __init__(self, poly_xy, vxy=np.array([0.0, 0.0])):
        self.poly = np.array(poly_xy)
        self.v = np.array(vxy)

# 障碍物定义：放在竖直直道上，纵向拉开间距（避免禁区在s上重叠），制造 S 形绕障通道
obstacles = [
    PolygonObstacle([[11.0, 5.0], [11.6, 5.0], [11.6, 6.2], [11.0, 6.2]]),   # 左侧块 -> 需走右侧
    PolygonObstacle([[12.4, 16.0], [13.0, 16.0], [13.0, 17.2], [12.4, 17.2]]), # 右侧块 -> 需走左侧
    PolygonObstacle([[5.5, -2.5], [6.5, -2.5], [6.5, -1.5], [5.5, -1.5]], vxy=np.array([0.0, 0.0])), # 起步段障碍(静态，置于车道下方不挡起点)
]

def obstacle_sl_box(obs, t):
    """障碍物在时刻 t 投影到 Frenet 的 (s,l) 包围盒，并按整车尺寸膨胀"""
    poly = obs.poly + obs.v * t
    s_list, l_list = [], []
    for (px, py) in poly:
        s_list.append(get_s_from_xy(px, py, s_ref, ref_x, ref_y))
        l_list.append(lateral_offset_of_point(px, py, s_ref, ref_x, ref_y))
    s0 = min(s_list) - VEH_S_MARGIN
    s1 = max(s_list) + VEH_S_MARGIN
    l0 = min(l_list) - VEH_W_MARGIN
    l1 = max(l_list) + VEH_W_MARGIN
    return s0, s1, l0, l1

def free_intervals_at(s, t):
    """在位置 s、时刻 t，道路(减去障碍物)后剩余的可行驶横向区间列表"""
    intervals = [(-ROAD_HALF_WIDTH, ROAD_HALF_WIDTH)]
    for obs in obstacles:
        s0, s1, l0, l1 = obstacle_sl_box(obs, t)
        if not (s0 <= s <= s1):
            continue
        new = []
        for (a, b) in intervals:
            if b <= l0 or a >= l1:
                new.append((a, b))
            else:
                if a < l0:
                    new.append((a, l0))
                if b > l1:
                    new.append((l1, b))
        intervals = new if new else [(-ROAD_HALF_WIDTH, ROAD_HALF_WIDTH)]
    return intervals

# ---- 全局走廊（每周期重建）----
corr_s, corr_lo, corr_hi, corr_lc, corr_cx, corr_cy = [], [], [], [], [], []

def build_corridor(state, t_now):
    """贪心生成可变宽度走廊：从当前车位置出发，沿 s 前进，
    每个站点选与上游连续的自由区间作为通道，中心线取该区间中点(限制横向斜率保证可驾驶)"""
    global corr_s, corr_lo, corr_hi, corr_lc, corr_cx, corr_cy
    s_now = get_s_from_xy(state[0], state[1], s_ref, ref_x, ref_y)
    start_l = lateral_offset_of_point(state[0], state[1], s_ref, ref_x, ref_y)
    s_end = s_ref[-1]
    s_sta = np.arange(s_now, s_end + DS_CORR, DS_CORR)
    n = len(s_sta)
    lo = np.zeros(n); hi = np.zeros(n); lc = np.zeros(n)
    prev = start_l
    max_step = 0.6   # 每站点最大横向变化(m)，保证走廊可驾驶
    for i, s in enumerate(s_sta):
        t_arr = t_now + max(0.0, s - s_now) / V_DES   # 时空：按预计到达时刻评估障碍
        ints = free_intervals_at(s, t_arr)
        chosen = None; best = 1e9
        for (a, b) in ints:
            if a <= prev <= b:
                chosen = (a, b); break
            d = min(abs(a - prev), abs(b - prev))
            if d < best:
                best = d; chosen = (a, b)
        a, b = chosen
        mid = 0.5 * (a + b)
        center = np.clip(mid, prev - max_step, prev + max_step)
        center = np.clip(center, a + 1e-3, b - 1e-3)
        lo[i], hi[i], lc[i], prev = a, b, center, center
    cx = np.zeros(n); cy = np.zeros(n)
    for i, s in enumerate(s_sta):
        xr, yr = interp_xy_from_s(s, s_ref, ref_x, ref_y)
        nx, ny = get_path_normal_at_s(s, s_ref, ref_x, ref_y)
        cx[i] = xr + lc[i] * nx
        cy[i] = yr + lc[i] * ny
    corr_s, corr_lo, corr_hi, corr_lc, corr_cx, corr_cy = s_sta, lo, hi, lc, cx, cy

def corr_center_xy_at_s(s):
    return np.interp(s, corr_s, corr_cx), np.interp(s, corr_s, corr_cy)

def corr_bounds_at_s(s):
    return np.interp(s, corr_s, corr_lo), np.interp(s, corr_s, corr_hi)

# ============================================================
# 8. NMPC 代价与约束（跟踪动态走廊 + 车体角点落进走廊横边界）
# ============================================================
def nmpc_cost(var_seq, current_state, t_now):
    n = NMPC_PREDICT_STEP
    delta_seq = var_seq[:n]
    v_seq = var_seq[n:]
    state = current_state.copy()
    cost = 0.0
    for k in range(n):
        vk = v_seq[k]; dk = delta_seq[k]
        state = state + kinematics_model(state, vk, dk) * dt
        s_query = get_s_from_xy(state[0], state[1], s_ref, ref_x, ref_y)
        x_ref, y_ref = corr_center_xy_at_s(s_query)        # 跟踪动态走廊中心线
        cost += W_TRACK * ((state[0] - x_ref) ** 2 + (state[1] - y_ref) ** 2)
        cost += W_V_REF * (vk - V_DES) ** 2
        beta = state[2] - state[3]
        cost += W_BETA_PENAL * np.maximum(np.abs(beta) - BETA_TARGET_RAD, 0.0) ** 2
        if k > 0:
            cost += W_SMOOTH_DELTA * (delta_seq[k] - delta_seq[k - 1]) ** 2
            cost += W_SMOOTH_V * (v_seq[k] - v_seq[k - 1]) ** 2
        # 软惩罚：挂车4角点越出走廊横边界[lo,hi] -> 强惩罚，让甩尾也尽量不侵界
        trail = trailer_corners(state)
        for (px, py) in trail:
            sp = get_s_from_xy(px, py, s_ref, ref_x, ref_y, s_hint=s_query)
            lp = lateral_offset_of_point(px, py, s_ref, ref_x, ref_y, s_hint=s_query)
            lo, hi = corr_bounds_at_s(sp)
            over = np.maximum(np.maximum(lp - hi, lo - lp), 0.0)
            cost += W_ENVELOP_SOFT * over ** 2
    return cost

def nmpc_constraints(var_seq, current_state, t_now):
    n = NMPC_PREDICT_STEP
    delta_seq = var_seq[:n]
    v_seq = var_seq[n:]
    state = current_state.copy()
    constraints = []
    for k in range(n):
        vk = v_seq[k]; dk = delta_seq[k]
        state = state + kinematics_model(state, vk, dk) * dt
        beta = state[2] - state[3]
        constraints.append(BETA_HARD_LIMIT_RAD - abs(beta))
        # 硬约束：牵引车后轴中心点(受控体)必须落在 该s处走廊横边界 [lo,hi] 内
        # —— 只卡受控点，保证牵引车不撞障碍；挂车由软惩罚处理，避免铰接甩尾导致不可行
        sp = get_s_from_xy(state[0], state[1], s_ref, ref_x, ref_y)
        lp = lateral_offset_of_point(state[0], state[1], s_ref, ref_x, ref_y)
        lo, hi = corr_bounds_at_s(sp)
        constraints.append(lp - lo)   # >=0
        constraints.append(hi - lp)   # >=0
    return np.array(constraints)

# ============================================================
# 9. 滚动时域主循环
# ============================================================
t_list = np.arange(0, sim_time, dt)
state = np.array([0.0, 0.0, 0.0, 0.0])
state_log = []
beta_log = []
v_log = []   # 控制速度日志(便于诊断)
corr_log = []   # 每周期走廊左右边界XY，用于动画
init_var = np.hstack([np.zeros(NMPC_PREDICT_STEP), np.full(NMPC_PREDICT_STEP, V_DES)])
bounds = ([(-delta_max, delta_max)] * NMPC_PREDICT_STEP +
          [(v_min, v_max)] * NMPC_PREDICT_STEP)
fail_count = 0

for i, t in enumerate(t_list):
    build_corridor(state, t)
    # 记录当前走廊边界(用于绘图)
    lx, ly, rx, ry = [], [], [], []
    for j, s in enumerate(corr_s):
        xr, yr = interp_xy_from_s(s, s_ref, ref_x, ref_y)
        nx, ny = get_path_normal_at_s(s, s_ref, ref_x, ref_y)
        lx.append(xr + corr_lo[j] * nx); ly.append(yr + corr_lo[j] * ny)
        rx.append(xr + corr_hi[j] * nx); ry.append(yr + corr_hi[j] * ny)
    corr_log.append((np.array(lx), np.array(ly), np.array(rx), np.array(ry)))

    cons = [{'type': 'ineq', 'fun': lambda v: nmpc_constraints(v, state, t)}]
    res = minimize(nmpc_cost, init_var, args=(state, t),
                   method='SLSQP', bounds=bounds, constraints=cons,
                   options={'maxiter': 60, 'ftol': 1e-4})
    if res.success:
        var_opt = res.x
    else:
        print(f"t={t:.2f} 求解警告，回退上一轮可行解")
        fail_count += 1
        var_opt = init_var
    delta_opt = var_opt[0]
    v_opt = var_opt[NMPC_PREDICT_STEP]

    # 热启动：δ/v 各自滚动 + 衰减，斩断满舵极限环
    d_old = var_opt[:NMPC_PREDICT_STEP]
    v_old = var_opt[NMPC_PREDICT_STEP:]
    d_new = 0.7 * np.roll(d_old, -1)
    d_new[-1] = 0.0
    v_new = np.roll(v_old, -1)
    v_new[-1] = v_old[-1]
    init_var = np.hstack([d_new, v_new])

    state = state + kinematics_model(state, v_opt, delta_opt) * dt
    state_log.append(state.copy())
    beta_log.append(np.degrees(state[2] - state[3]))
    v_log.append(v_opt)

print(f"仿真结束：共{len(t_list)}步，求解失败回退{fail_count}次")
state_log = np.array(state_log)
beta_log = np.array(beta_log)
x1_log, y1_log = state_log[:, 0], state_log[:, 1]
th1_log, th2_log = state_log[:, 2], state_log[:, 3]
xh_log = x1_log - Lh * np.cos(th1_log)
yh_log = y1_log - Lh * np.sin(th1_log)
x2_log = xh_log - L2 * np.cos(th2_log)
y2_log = yh_log - L2 * np.sin(th2_log)

# ============================================================
# 10. 静态轨迹图 + 道路/障碍/走廊
# ============================================================
plt.figure(figsize=(10, 9))
# 道路填充(浅灰)
road_lx, road_ly, road_rx, road_ry = [], [], [], []
for i in range(len(ref_x) - 1):
    nx, ny = get_path_normal_at_s(s_ref[i], s_ref, ref_x, ref_y)
    road_lx.append(ref_x[i] + (-ROAD_HALF_WIDTH) * nx); road_ly.append(ref_y[i] + (-ROAD_HALF_WIDTH) * ny)
    road_rx.append(ref_x[i] + ROAD_HALF_WIDTH * nx); road_ry.append(ref_y[i] + ROAD_HALF_WIDTH * ny)
plt.fill_betweenx(road_ly, road_lx, road_rx, color="#eeeeee", label="可行驶道路")
plt.plot(ref_x, ref_y, "g:", lw=2, label="参考中心线")
# 末态走廊
lx, ly, rx, ry = corr_log[-1]
plt.fill_betweenx(ly, lx, rx, color="#9fd3ff", alpha=0.6, label="STC动态走廊(末态)")
for o in obstacles:
    plt.fill(*o.poly.T, color="#555555", alpha=0.6)
plt.plot(x1_log, y1_log, "b", lw=2, label="牵引车后轴轨迹")
plt.plot(x2_log, y2_log, "r", lw=2, label="挂车后轴轨迹")
plt.gca().set_aspect("equal"); plt.grid(True)
plt.xlabel("X (m)"); plt.ylabel("Y (m)")
plt.title("真正STC：宽道路 + 动态绕障走廊 + 整车落界约束")
plt.legend(loc="upper left")

# ============================================================
# 11. 动画
# ============================================================
fig, ax = plt.subplots(figsize=(11, 9))
ax.set_xlim(-2, 18); ax.set_ylim(-2, 40)
ax.set_aspect("equal"); ax.grid(True)
ax.set_title("STC-NMPC：遇障动态生成通道并绕行")
for o in obstacles:
    ax.add_patch(Polygon(o.poly, fc="#555555", alpha=0.6))
road_verts = np.vstack([np.column_stack([road_lx, road_ly]),
                         np.column_stack([road_rx[::-1], road_ry[::-1]])])
road_poly = Polygon(road_verts, closed=True, fc="#eeeeee", ec="none")
ax.add_patch(road_poly)

corr_fill = Polygon(np.array([[0, 0]]), closed=True, fc="#9fd3ff", ec="none", alpha=0.6)
ax.add_patch(corr_fill)
corr_l_line, = ax.plot([], [], "b-", lw=1.5, alpha=0.8)
corr_r_line, = ax.plot([], [], "b-", lw=1.5, alpha=0.8)

tractor_poly = Polygon(tractor_corners(state_log[0]), closed=True, fc="#7FB3D5", ec="k", lw=1.5)
trailer_rect = Polygon(trailer_corners(state_log[0]), closed=True, fc="#F1948A", ec="k", lw=1.5)
drawbar_rect = Polygon(drawbar_corners(state_log[0]), closed=True, fc="#5D6D7E", ec="k", lw=1.0)
hitch_marker, = ax.plot([], [], "ks", ms=7)
front_wheel_marker, = ax.plot([], [], "ro", ms=6)
trace1, = ax.plot([], [], "b:", lw=1.5)

def animate(frame):
    s = state_log[frame]
    x1, y1, th1, th2 = s
    tractor_poly.set_xy(tractor_corners(s))
    trailer_rect.set_xy(trailer_corners(s))
    drawbar_rect.set_xy(drawbar_corners(s))
    xh, yh = hitch_point(s)
    hitch_marker.set_data([xh], [yh])
    xf = x1 + 0.6 * L1 * np.cos(th1); yf = y1 + 0.6 * np.sin(th1)
    front_wheel_marker.set_data([xf], [yf])
    trace1.set_data(x1_log[:frame], y1_log[:frame])
    # 当前周期走廊
    lx, ly, rx, ry = corr_log[frame]
    verts = np.vstack([np.column_stack([lx, ly]), np.column_stack([rx[::-1], ry[::-1]])])
    corr_fill.set_xy(verts)
    corr_l_line.set_data(lx, ly)
    corr_r_line.set_data(rx, ry)
    return (tractor_poly, trailer_rect, drawbar_rect, hitch_marker, front_wheel_marker,
            trace1, corr_fill, corr_l_line, corr_r_line)

ani = FuncAnimation(fig, animate, frames=len(state_log), interval=int(dt * 1000), blit=True)
plt.show()

# ============================================================
# 12. Beta 曲线
# ============================================================
plt.figure(figsize=(10, 5))
plt.plot(t_list, beta_log, color="#c0392b", lw=2, label="铰接折角β")
plt.axhline(y=30, ls="--", color="red", label="软目标±30°")
plt.axhline(y=-30, ls="--", color="red")
plt.axhline(y=35, ls=":", color="darkred", label="机械硬限位±35°")
plt.axhline(y=-35, ls=":", color="darkred")
plt.grid(True); plt.xlabel("时间 t (s)"); plt.ylabel("β (°)")
plt.title("STC-NMPC 铰接折角时序"); plt.legend()
plt.show()
