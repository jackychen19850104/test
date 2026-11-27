import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon
#########off-axle（非同轴铰接）三轮阿克曼牵引车 + 全挂车【第二阶段闭环版本】########
# 采用 Pure Pursuit 几何预瞄闭环控制器，实现轨迹跟踪以及铰接折角超限的事后安全保护
'''
整个代码的底层逻辑：
1. `generate_reference_path()` 生成牵引车参考轨迹
2. `pure_pursuit_controller()`：几何计算，输出原始转向 `delta_raw`（只管跟路径，不知道挂车）
3. `beta_safety_protection()`：拦截 `delta_raw`，读取实时铰接角 β，分级修改转向
4. 修正后的 `delta_final` 送入运动学积分，更新牵引车、挂车姿态，算出下一时刻的 β
5. 循环迭代
'''
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 黑体，Windows自带
plt.rcParams["axes.unicode_minus"] = False
# ===================== 1. 车辆参数【完全沿用第一阶段CAD参数，无修改】=====================
TRACTOR_LEN, TRACTOR_WID = 1.82, 1.06   # 牵引车本体长宽(m)
TRAILER_LEN, TRAILER_WID = 2.5, 1.3     # 挂车矩形：长2.5m x 宽1.3m
REAR_OVERHANG = 0.45                    # 牵引车后驱动轴到车尾距离
# 【重点】L1 轴距 = 前转向轮中心 到后双驱动轮中心距离，CAD：908.59mm
L1 = 0.91                               
# ---- 全挂车（full-trailer）连接：插销固定在牵引车车尾 ----
Lh = REAR_OVERHANG                       # 后轴 -> 插销（插销就在车尾正后方）
DRAWBAR_LEN = 0.8                        # 连接杆长度：插销 -> 挂车前端
DRAWBAR_WID = 0.2                        # 连接杆显示宽度
L2 = DRAWBAR_LEN + TRAILER_LEN/2         # 插销 -> 挂车后轴 
v_max = 2.0                              
delta_max = np.radians(30)                # 前轮转向角最大 ±30°
dt = 0.05
sim_time = 20                            # 第二阶段拉长仿真时间，完整跑完参考轨迹
# ===================== 【第二阶段新增】安全边界参数（匹配前期讨论三级防护） =====================
BETA_SOFT_LIMIT_DEG = 30.0     # NMPC/规划软约束上限，算法控制目标边界  NMPC 轨迹优化里的代价约束，不是立刻切断、硬卡死；优化求解的时候会优先让铰接角尽量不超过 ±30°。
BETA_WARN_LIMIT_DEG = 32.0     # 告警保护阈值，超过该值强制回正方向盘
PURE_PURSUIT_LD = 1.2          # 纯跟踪预瞄距离，模拟人眼向前看的距离    (设 1.2m是这个底盘、这个车速区间调出来的折中值，兼顾跟踪精度 + 转向平顺性。)
"""
1. |β| ≤ 30°：正常模式，NMPC 自由优化，正常转向调速
2. 30°＜|β| ≤ 32°：已经超出算法优选区间，进入警戒区，开始加重惩罚、优先压制夹角
3. |β| ＞ 32°：触发安全保护逻辑，**不再优先跟踪路径，强制回正转向、降速，把铰接角拉回来**   
"""
# ===================== 2. 运动学模型【完全复用原版，方程无改动】 =====================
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
    # dth2挂车的横摆角速度；`- Lh * dth1 * np.cos(beta)` 是RWA后部放大效应项
    dth2 = (v * np.sin(beta) - Lh * dth1 * np.cos(beta)) / L2   
    return np.array([dx1, dy1, dth1, dth2])  #这个函数输出状态导数四个状态量的变化率
# ===================== 3. 几何计算【全部复用第一阶段代码，完全不变】 =====================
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
# =========【原版保留】三轮牵引车轮廓函数，适配单前轮+双后轮几何包络=========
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
    """绘制三轮牵引车、连接杆、挂车、铰接插销【原版保留，包含你定义的前轮标记】"""
    tractor_poly = Polygon(tractor_corners(state), closed=True,
                           fc="#7FB3D5", ec="k", lw=1.5, alpha=alpha)
    ax.add_patch(tractor_poly)
    ax.add_patch(Polygon(drawbar_corners(state), closed=True,
                        fc="#5D6D7E", ec="k", lw=1.0, alpha=alpha))
    ax.add_patch(Polygon(trailer_corners(state), closed=True,
                        fc="#F1948A", ec="k", lw=1.5, alpha=alpha))
    xh, yh = hitch_point(state)
    ax.plot(xh, yh, "ks", ms=7, zorder=5)
    # 【完全保留你的前轮位置计算逻辑 x_front = state[0] + 0.6 * L1 * np.cos(state[2])】
    x_front = state[0] + 0.6 * L1 * np.cos(state[2])
    y_front = state[1] + 0.6 * L1 * np.sin(state[2])
    ax.plot(x_front, y_front, "ro", ms=8, zorder=5)
# ===================== 【第二阶段新增模块1：生成参考轨迹】 =====================
def generate_reference_path():
    """
    这条路径是**牵引车自身后驱动轴要去跟踪的轨迹**，不是挂车的轨迹！
    路径设计：直道 -> 90°圆弧转弯 -> 直道，用来验证闭环跟踪+折角保护   直行 8 米，然后 4 米半径急左转，再直行 8 米。选用 4m 小半径转
    重点：转弯半径 4m，对咱们三轮阿克曼 + off-axle 挂车来说，属于偏小的急弯，很容易把铰接角顶上去，刚好用来测试 β=30° 软约束、32° 告警保护！
    输出 ref_x, ref_y：参考路径坐标点
    """
    # 第一段：直行段，沿X轴前进
    seg1_x = np.linspace(0, 8, 80)   #在 0 ~ 8 米之间，均匀生成 80 个 x 坐标点
    seg1_y = np.zeros_like(seg1_x)   #y 不变 = 0，沿着 X 轴水平向右直行，直行长度 8m
    # 第二段：圆弧左转，转弯半径R=4m    θ 从 0 到 π/2：起点 (8,0)，终点 (12,4)，刚好向左转 90 度
    R = 4.0
    theta_arc = np.linspace(0, np.pi/2, 80)  #左转 90°（π/2 rad），转弯半径 R=4m，同样取 80 个点
    seg2_x = 8 + R * np.sin(theta_arc)
    seg2_y = 0 + R * (1 - np.cos(theta_arc))
    # 第三段：转弯结束后的直行段，沿Y方向向上
    seg3_x = np.full(80, 8+R)   #`8+R = 12`，x 固定等于 12m 不变
    seg3_y = np.linspace(R, R+8, 80)   #y 从 4 走到 12，一共 8m，沿着竖直 Y 轴向上直行
    # 拼接三段路径   参考轨迹：直道→圆弧→直道。总点数：80+80+80=240 个路点。
    ref_x = np.concatenate([seg1_x, seg2_x, seg3_x])
    ref_y = np.concatenate([seg1_y, seg2_y, seg3_y])
    return ref_x, ref_y   #返回所有参考点的 x、y 数组，交给 PurePursuit 或者 NMPC 模块使用，作为牵引车跟踪目标。
# ===================== 【第二阶段新增模块2：Pure Pursuit 纯跟踪控制器】 =====================
def pure_pursuit_controller(state, ref_x, ref_y, Ld):
    """
    Pure Pursuit是你的**基线控制器**，用来和后面 NMPC 做对比,基本原理：
    模拟人类驾驶员，在参考路径上找一个前方预瞄点，计算方向盘转角，让车辆跟踪目标路径
    输入：
        state：车辆状态[x1,y1,th1,th2]
        x1,y1：牵引车后驱动轴坐标（我们路径跟踪的控制点！
        th1：牵引车航向角（车身朝向，世界坐标系，弧度）
        th2：第一节挂车航向角，这个函数里纯跟踪不用它，所以用下划线丢掉
        Ld：预瞄距离 Lookahead Distance，就是前面你那个 `PURE_PURSUIT_LD =1.2
    输出：delta_raw：控制器输出原始前轮转向角（未经过折角保护修正）
    **几何跟踪控制器，不做预测、不优化代价、不感知铰接角，纯几何几何求解转向**。
    """
    #关键理解：纯跟踪是**牵引车单体的控制器**，它天生看不到挂车甩尾、铰接角风险；这也是为什么我们必须在外面单独加一层 β 铰接角安全保护。
    
    x1, y1, th1, _ = state
    # 1. 查找当前距离车辆最近的路径点
    
    dist_all = np.sqrt((ref_x - x1)**2 + (ref_y - y1)**2)  #`dist_all`：当前车后轴到路径上每一个路点的欧氏距离数组
    nearest_idx = np.argmin(dist_all)   #`np.argmin`：取出距离最小那个点的下标     作用：定位车辆在整条参考轨迹上的位置，作为向后搜索预瞄点的起点。
    
    # 2. 沿着路径向前搜索，Pure Pursuit 里面找预瞄点的核心片段
    #在参考路径 `ref_x, ref_y`（参考轨迹点列）上，从离当前车辆最近点往后，找到**距离小车刚好达到预瞄距离 Ld 的那个路径点**，这个点就是预瞄目标点 `(tx, ty)`。
    target_idx = nearest_idx   #先初始化：默认先拿最近点作为候选预瞄点。
    for i in range(nearest_idx, len(ref_x)):  #循环：**从最近点的下标开始，沿着路径向前遍历路径点（往后走，沿着行驶方向）**
        dist = np.sqrt((ref_x[i] - x1)**2 + (ref_y[i] - y1)**2)  #当前遍历到的路径点车辆的欧氏直线距离（直线距离，不是沿路径弧长！这点很重要） 这是经典纯跟踪的固有误差来源
        if dist >= Ld:   #一旦找到第一个点，满足【车子到该点的直线距离 ≥ 预瞄距离 Ld】把这个点标记为预瞄点
            target_idx = i
            break
    tx, ty = ref_x[target_idx], ref_y[target_idx]   #取出最终预瞄点的坐标 `(tx, ty)`，交给后面的转向控制器计算转角 delta。
    
    
    # 3. 计算预瞄点相对车身的夹角（车头要转多少角度才能正对预瞄点）
    alpha_world = np.arctan2(ty - y1, tx - x1)   #alpha_{world}：世界坐标系下，从车后轴指向预瞄点的方位角
    alpha_vehicle = alpha_world - th1  #alpha_{vehicle}：预瞄点相对于牵引车自身车头朝向的夹角（车身局部坐标系）
    # 4. Pure Pursuit 核心公式，计算前轮转向角delta_raw
    #这个公式**完全没有挂车相关项**！它根本不知道后面拖着 off-axle 被动挂车，不知道 jackknife 风险。这就是基线方案的短板：路径跟踪优先，铰接角失控风险必须外挂保护逻辑。
    delta_raw = np.arctan2(2 * L1 * np.sin(alpha_vehicle), Ld)  
    # 算出来的转向角不能超过前轮机械最大转角，防止输出非法控制量。
    delta_raw = np.clip(delta_raw, -delta_max, delta_max)
    return delta_raw, tx, ty
# ===================== 【第二阶段新增模块3：三级铰接折角安全保护逻辑】 =====================
def beta_safety_protection(delta_raw, state):
    """
    三级安全防护（和前期方案完全对齐）：  在纯跟踪算出原始转向角 `delta_raw` 之后、下发到底层执行之前做拦截修正。
    1. |β|<30°：安全区间，不干预控制器输出
    2. 30°<|β|<32°：告警区间，削减转向输入，抑制折角继续增大
    3. |β|>32°：紧急保护，直接回正方向盘，防止撞击机械硬限位±45°
    参数：
        delta_raw: 纯跟踪控制器原始输出转向角
        state: 车辆当前状态
    返回：delta_final：保护修正后的最终转向角；beta_deg；保护触发标记
    """
    th1, th2 = state[2], state[3]
    beta_deg = np.degrees(th1 - th2)  #把弧度转为角度
    abs_beta = abs(beta_deg)
    protect_trigger = False  #护触发标志位，默认 False（未触发保护），给仿真日志、动画、告警面板用，方便我们统计保护触发次数。
    if abs_beta < BETA_SOFT_LIMIT_DEG:
        # 安全区间，直接使用控制器输出
        delta_final = delta_raw
    elif abs_beta < BETA_WARN_LIMIT_DEG:
        # 超过软约束30°，削减50%转向，抑制折角上涨
        delta_final = delta_raw * 0.5  #把转向幅度减半 → 牵引车转向动作变缓，不再继续 “拉扯” 挂车，阻止 β 继续快速冲高，给系统留出自然回拉的机会。
        protect_trigger = True   #系数 0.5 是可调参数；调大一点响应柔和，调小一点抑制更强。
    else:
        # 超过告警阈值32°，紧急回正，方向盘置零   
        delta_final = 0.0   #夹角已经逼近危险区，再继续转向，β 会快速冲向 45° 机械限位，极易折刀。
        protect_trigger = True
    return delta_final, beta_deg, protect_trigger
# ===================== 【第二阶段：闭环仿真主循环，替换原版开环输入   运动学积分更新牵引车 + 挂车姿态】 =====================
t_list = np.arange(0, sim_time, dt)
state = np.array([0.0, 0.0, 0.0, 0.0])  #起点 (0,0)，牵引车、挂车初始航向角都是 0（车头沿 x 轴朝右），和生成的参考路径起点对齐。
state_log = []  #每一步完整状态 [x1,y1,th1,th2]，用来画牵引车、挂车车体动画、轨迹
beta_log = []   #每一步铰接角 β（度），用来画 β 随时间变化曲线，看有没有冲到 30/32 阈值
protect_log = []  #布尔标记，记录每个时刻安全保护有没有触发，统计保护触发次数、触发时间段
# 加载参考轨迹
ref_x, ref_y = generate_reference_path()   #调用前面的函数，生成【直道→90° 圆弧转弯→直道】的牵引车参考路径，全程在仿真开始前一次性生成，仿真过程中不再改动。
v_fixed = 1.0  # 固定行驶速度1m/s，后续阶段可扩展速度规划   这套基线 PurePursuit 方案**只有转向控制，没有速度规划**；速度写死不变。
for i, t in enumerate(t_list):
    # 1. 调用纯跟踪控制器，得到原始转向角  输出：**没有经过安全修正的原始前轮转向角 delta_raw**，以及预瞄点坐标（tx,ty，给动画可视化用）
    delta_raw, target_x, target_y = pure_pursuit_controller(state, ref_x, ref_y, PURE_PURSUIT_LD)  #pure_pursuit 只关心牵引车跟路径，完全不看挂车、β
    # 2. 执行铰接折角安全保护，修正转向角（核心安全层）   把上一步的原始转向角送进去，读取当前 state 里面 th1、th2 算出铰接角 β，执行三级保护逻辑
    delta_final, beta_deg, is_protect = beta_safety_protection(delta_raw, state)
    # 3. 运动学模型更新状态（原版kinematics_model，无修改）   数值欧拉积分，向前推演一步车辆运动（仿真核心动力学 / 运动学递推）
    state = state + kinematics_model(state, v_fixed, delta_final) * dt
    
    # 日志打印：保护触发时输出告警
    if is_protect:
        print(f"【折角保护触发】t={t:.2f}s，β={beta_deg:.2f}°，已修正转向角")
    
    # 记录仿真数据
    state_log.append(state.copy())
    beta_log.append(beta_deg)
    protect_log.append(is_protect)
# 日志数组处理，用于绘图
state_log = np.array(state_log)
x1_log, y1_log = state_log[:, 0], state_log[:, 1]
th1_log, th2_log = state_log[:, 2], state_log[:, 3]
xh_log = x1_log - Lh * np.cos(th1_log)
yh_log = y1_log - Lh * np.sin(th1_log)
x2_log = xh_log - L2 * np.cos(th2_log)   # 挂车后轴轨迹
y2_log = yh_log - L2 * np.sin(th2_log)
# ===================== 5. 轨迹对比图（新增参考轨迹虚线对比） =====================
plt.figure(figsize=(9, 7))
plt.plot(ref_x, ref_y, "k--", label="参考轨迹(牵引车后轴目标)", lw=2)
plt.plot(x1_log, y1_log, "b", label="牵引车后驱动轴实际轨迹", lw=2)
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
plt.title("第二阶段：闭环轨迹跟踪 + 铰接折角安全保护")
plt.legend(loc="upper left")
plt.show()
# ===================== 6. 动画可视化【完全复用原版动画绘制逻辑，新增参考轨迹 + 插销处实时β文字】 =====================
# ===================== 6. 动画可视化：强制修复不运动问题 =====================
fig, ax = plt.subplots(figsize=(11, 7))
ax.set_xlim(-3, 16)
ax.set_ylim(-3, 14)
ax.set_aspect("equal")
ax.grid(True)
ax.set_title("Off-axle全挂车｜三轮阿克曼牵引车【闭环跟踪仿真】")

# 参考轨迹
ax.plot(ref_x, ref_y, "k--", lw=1.5, label="参考轨迹")

# 初始化车辆图形
tractor_poly = Polygon(tractor_corners(state_log[0]), closed=True,
                       fc="#7FB3D5", ec="k", lw=1.5)
trailer_rect = Polygon(trailer_corners(state_log[0]), closed=True,
                       fc="#F1948A", ec="k", lw=1.5)
drawbar_rect = Polygon(drawbar_corners(state_log[0]), closed=True,
                       fc="#5D6D7E", ec="k", lw=1.0)

# 标记线
hitch_marker, = ax.plot([], [], "ks", ms=7)
front_wheel_marker, = ax.plot([], [], "ro", ms=6)
trace1, = ax.plot([], [], "b-", lw=2, label="牵引车后轴轨迹")
trace2, = ax.plot([], [], "r-", lw=2, label="挂车后轴轨迹")

# β文字：放在牵引车下方
beta_text = ax.text(
    0, 0, "",
    fontsize=18,
    weight="bold",
    ha="center",
    va="top",
    zorder=10
)

ax.add_patch(tractor_poly)
ax.add_patch(trailer_rect)
ax.add_patch(drawbar_rect)
ax.legend(loc="upper left")

print("调试：state_log 长度 =", len(state_log))
print("调试：beta_log 前5个值 =", beta_log[:5])

def animate(frame):

    s = state_log[frame]

    # 更新牵引车、挂车、连接杆
    tractor_poly.set_xy(tractor_corners(s))
    trailer_rect.set_xy(trailer_corners(s))
    drawbar_rect.set_xy(drawbar_corners(s))

    # 更新插销标记！重点：改成 [xh], [yh]
    xh, yh = hitch_point(s)
    hitch_marker.set_data([xh], [yh])

    # 更新前轮红点！同样包成列表
    x_front = s[0] + 0.6 * L1 * np.cos(s[2])
    y_front = s[1] + 0.6 * L1 * np.sin(s[2])
    front_wheel_marker.set_data([x_front], [y_front])

    # 更新轨迹
    trace1.set_data(x1_log[:frame + 1], y1_log[:frame + 1])
    trace2.set_data(x2_log[:frame + 1], y2_log[:frame + 1])

    # 更新β文字：牵引车下方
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

    # 车辆偏右时，文字放牵引车右边；否则放下方
    if x_trac > 8:
        # 右边显示
        beta_text.set_position((x_trac + 0.55, y_trac))
        beta_text.set_horizontalalignment("left")
    else:
        # 默认下方显示
        beta_text.set_position((x_trac, y_trac - 1.2))
        beta_text.set_horizontalalignment("center")

    beta_text.set_color(txt_color)


    return (
        tractor_poly,
        trailer_rect,
        drawbar_rect,
        hitch_marker,
        front_wheel_marker,
        trace1,
        trace2,
        beta_text
    )


ani = FuncAnimation(
    fig,
    animate,
    frames=range(len(state_log)),
    interval=int(dt * 1000),
    blit=False
)

plt.show()



# ===================== 独立静态 β 铰接角曲线图 =====================
t_array = np.arange(len(beta_log)) * dt

plt.figure(figsize=(8, 5))
plt.plot(t_array, beta_log, label="铰接折角 β", color="#c0392b", linewidth=2)

plt.axhline(y=BETA_SOFT_LIMIT_DEG, linestyle="--", color="orange", label=f"软约束上限 ±{BETA_SOFT_LIMIT_DEG}°")
plt.axhline(y=-BETA_SOFT_LIMIT_DEG, linestyle="--", color="orange")

plt.axhline(y=BETA_WARN_LIMIT_DEG, linestyle="--", color="red", label=f"告警阈值 ±{BETA_WARN_LIMIT_DEG}°")
plt.axhline(y=-BETA_WARN_LIMIT_DEG, linestyle="--", color="red")

plt.grid(True)
plt.xlabel("时间 t (s)")
plt.ylabel("铰接折角 β (°)")
plt.title("第二阶段闭环｜铰接折角时序曲线，带主动保护")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
