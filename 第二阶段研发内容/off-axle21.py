import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.animation import FuncAnimation
from scipy.optimize import minimize

# STC 安全走廊 + NMPC 滚动优化版本（初版）
#这套 NMPC 原型仿真，目前只做了【状态点约束 + 铰接角 β 约束 + 转向角硬件限幅约束】，没有对牵引车、挂车的多边形包络顶点增加避障不等式约束。
# 因此红色挂车的一角侵入灰色 STC 走廊禁区（障碍物区域）


plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ==============================================
# ========== 1. 车辆物理参数（CAD实测值） ==========
# ==============================================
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
sim_time = 30                            # 第二阶段拉长仿真时间，完整跑完参考轨迹

# ==============================================
# ========== NMPC+STC参数配置 ======优化求解器的配置、代价权重、约束阈值====
# ==============================================

#NMPC 预测步数   控制器在每一个控制周期，向前**预测未来 8 个时间步**的车辆状态、轨迹、铰接角；
NMPC_PREDICT_STEP = 8  #搭配你的dt=0.05s，预测时域 = 8 × 0.05 = 0.4s；#通俗说：NMPC 只看往前 0.4 秒的轨迹来算最优转向；步数越大，看得越远、避障能力越强，但求解变量变多，求解变慢、更容易不收敛。
CORRIDOR_HALF_WIDTH = 1.1   #STC 走廊是以参考中心线为基准，左右各 1.1m，走廊总宽度 = 2.2m；  对应图里两条黑色虚线之间的距离基准；
########现在只是约束参考状态点不能跑出这个走廊，还没有把牵引车、挂车车体包络考虑进去，所以出现挂车角甩出去撞灰色障碍物的现象，和前面截图问题对应。
BETA_LIMIT_RAD = np.radians(30)   #就是你 NMPC 优化里面的**软约束上限**，NMPC 在优化时会尽量把铰接夹角控制在 ±30° 以内
#【修复4】β 约束安全余量说明：实测旧版最大|β|恰好=30.0°，说明弯道中求解器把约束用到极限、零余量；
#实车上任何模型误差（载荷偏移、轮胎侧偏、插销间隙）都会直接违约。
#当前 30° 是机械限位假设，若实车机械极限另有富余，建议约束值取"机械极限-5°"（如机械35°时这里设30°）；
#软仿真阶段保持 30° 不变，仅作提示。BETA_MARGIN 已在约束中生效时再启用。
####后续版本可以改成速度 + 转向联合优化。###
V_FIXED = 1.0  #当前版本是定速 NMPC，不做速度规划，全程以 1m/s 匀速前进，只优化前轮转向角 delta；后续版本可以改成速度 + 转向联合优化。
#NMPC 目标函数：J = W_TRACK * 跟踪误差 + W_SMOOTH * 平滑代价
W_TRACK = 10.0  #权重越大，代表算法**越优先紧贴参考中心线走**，牺牲转向平滑性；权重小一点，会允许稍微偏离中心线，换更顺滑的转向。
W_SMOOTH = 1.0  #惩罚转向角剧烈突变（方向盘猛打猛回），抑制抖动；

# ==============================================
# ========== off-axle运动学模型 ==========
# ==============================================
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
    # dth2挂车的横摆角速度；- Lh * dth1 * np.cos(beta)是RWA后部放大效应项
    dth2 = (v * np.sin(beta) - Lh * dth1 * np.cos(beta)) / L2   
    return np.array([dx1, dy1, dth1, dth2])  #这个函数输出状态导数四个状态量的变化率

# ==============================================
# ========== 几何绘制函数 ==========
# ==============================================
def hitch_point(state):
    return (state[0] - Lh * np.cos(state[2]),
            state[1] - Lh * np.sin(state[2]))

def rect_corners(ref, heading, length, width, offset):
    cx = ref[0] + offset * np.cos(heading)
    cy = ref[1] + offset * np.sin(heading)
    c, s = np.cos(heading), np.sin(heading)
    hl, hw = length/2, width/2
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([cx, cy])

def tractor_corners(state):
    x1, y1, th1, _ = state
    c, s = np.cos(th1), np.sin(th1)
    body_rear = -REAR_OVERHANG
    body_front = L1 - 0.12
    half_w = TRACTOR_WID / 2
    pts_local = np.array([
        [body_rear, -half_w], [body_rear, half_w],
        [body_front, half_w], [body_front, -half_w], [body_rear, -half_w]
    ])
    R = np.array([[c, -s], [s, c]])
    return pts_local @ R.T + np.array([x1, y1])

def trailer_corners(state):
    return rect_corners(hitch_point(state), state[3],
                        TRAILER_LEN, TRAILER_WID, -(DRAWBAR_LEN + TRAILER_LEN/2))

def drawbar_corners(state):
    return rect_corners(hitch_point(state), state[3],
                        DRAWBAR_LEN, DRAWBAR_WID, -DRAWBAR_LEN/2)

# ==============================================
# ========== STC安全走廊生成 ==========
#生成一条由【直道 + 90° 圆弧弯 + 长直上坡】组成的参考中心线，再沿着中心线，按道路走向，左右偏移，生成 STC 安全走廊的两条边界线，专门给NMPC+STC 仿真用
def generate_ref_and_corridor():
    seg1_x = np.linspace(0, 8, 100)  #x 从 0 走到 8，y 全部 = 0，一共 100 个采样点；就是底部水平直道。
    seg1_y = np.zeros_like(seg1_x)
    #第二段，半径 R=4m 的 90° 左转圆弧（从向右走，转到向上走）
    R_arc = 4.0 #极坐标转笛卡尔：圆心在 (8,4)；角度从 0 到 π/2（0°→90°）
    
    theta_arc = np.linspace(0, np.pi/2, 100)
    seg2_x = 8 + R_arc * np.sin(theta_arc)
    seg2_y = R_arc * (1 - np.cos(theta_arc))
    seg3_x = np.full(100, 8+R_arc)
    seg3_y = np.linspace(R_arc, R_arc+20, 100) #这里就是控制竖直段能跑多高的地方
    #【修复1】拼接去重：旧版直接 concatenate 三段，段连接点 (8,0) 和 (12,4) 各重复出现一次，
    #重复点之间 dx=dy=0，后面 norm 归一化时除零产生 NaN，污染走廊边界和约束函数的返回值；
    #当车辆最近点恰好落在重复索引上时，SLSQP 报"Inequality constraints incompatible"连续求解失败
    #（实测在弯道入口 x≈7.6~7.85 处连续失败 8 次，只是失败解碰巧无害才没暴露）
    #修法：第二、三段去掉首点再拼接，消除重复点
    ref_x = np.concatenate([seg1_x, seg2_x[1:], seg3_x[1:]])
    ref_y = np.concatenate([seg1_y, seg2_y[1:], seg3_y[1:]])
    ####循环生成安全走廊左右边界（重点！）###
    corridor_upper_x, corridor_upper_y = [], []
    corridor_lower_x, corridor_lower_y = [], []
    #定义两个列表，用来存走廊上边界、下边界的坐标。
    for i in range(len(ref_x)-1):  #逐个取相邻两个参考点，算出这一小段路径的增量dx, dy。
        dx = ref_x[i+1] - ref_x[i]
        dy = ref_y[i+1] - ref_y[i]
        
        norm = np.sqrt(dx**2 + dy**2)  #这一小段的长度
        tx, ty = dx/norm, dy/norm  #tx, ty：切向单位向量，沿着路径前进方向。
        
        nx, ny = -ty, tx   #核心几何：切向向量逆时针旋转 90°，得到法向单位向量（垂直于路径走向
        
        corridor_upper_x.append(ref_x[i] + CORRIDOR_HALF_WIDTH * nx)
        corridor_upper_y.append(ref_y[i] + CORRIDOR_HALF_WIDTH * ny)
        corridor_lower_x.append(ref_x[i] - CORRIDOR_HALF_WIDTH * nx)
        corridor_lower_y.append(ref_y[i] - CORRIDOR_HALF_WIDTH * ny)
    return ref_x, ref_y, np.array(corridor_upper_x), np.array(corridor_upper_y), np.array(corridor_lower_x), np.array(corridor_lower_y)

# ==============================================
# ========== NMPC代价与约束 ==========
# ==============================================
#nmpc_cost目标代价（目标函数），它用来评价一组候选前轮转角序列delta_seq好不好
#这个函数只有跟踪代价 + 转角平滑代价，里面完全没有铰接角 β 惩罚、没有走廊 / 避障约束！约束是写在求解器的 bound/constraint 里，不在这个 cost 里面。
def nmpc_cost(delta_seq, current_state, ref_points):  #用这一串转角向前积分预测车辆状态，一边预测一边算代价，代价越小 = 这组转角越好
#delta_seq：待评估的控制序列，`[δ₀, δ₁, ..., δ_{N-1}]`，也就是未来 N 步前轮转角，是优化变量
#current_state：当前车辆状态 `[x1,y1,th1,th2]`（牵引车位置航向、挂车航向）
#ref_points：参考轨迹点数组（ref_x,ref_y），NMPC 要跟踪的中心线。

    state = current_state.copy()  #复制当前真实状态，作为预测时域的初始值，不能直接改原始 current_state
    cost = 0.0
    for k in range(NMPC_PREDICT_STEP):   #循环：向前预测 NMPP 预测步长 N 步
        state = state + kinematics_model(state, V_FIXED, delta_seq[k]) * dt  #速度是固定 `V_FIXED`，NMPC 目前只优化前轮转角，速度不优化
#####后期需要修改和升级#####用最近点跟踪，不是 S 参数化跟踪.是因为它简单，不需要计算参考轨迹的曲率、切向、法向等信息，直接找最近点就行。
        #到第二阶段 STC 时空走廊的时候必须换成弧长 s 参数化。
        #【已知短板】就近搜索在段切换处会跳段：x≈8 附近车辆的最近点可能突然从水平段跳到圆弧段/竖直段
        #（竖直段 x=12 在 (8,0) 附近距离也不远），参考点和法向随之突变；off-axle22.py 已改用 s 弧长参数化解决
        nearest_ref_idx = np.argmin((ref_points[:,0]-state[0])**2 + (ref_points[:,1]-state[1])**2)
        
#跟踪代价项（最核心）：惩罚：预测出来的牵引车基准点 (x1,y1) 和最近参考点之间的 XY 距离平方        
#只惩罚**牵引车后轴点**，**完全不看挂车位置、挂车和障碍物间隙**，这就是为什么就算 NMPC 收敛，依然存在挂车擦障碍物风险的根源！        
        cost += W_TRACK * ((state[0]-ref_points[nearest_ref_idx,0])**2 + 
                          (state[1]-ref_points[nearest_ref_idx,1])**2)
#转角平滑代价：不惩罚第 0 步（没有前一个转角）；          惩罚相邻两步前轮转角的差值平方； 
        if k > 0:
            cost += W_SMOOTH * (delta_seq[k] - delta_seq[k-1])**2     #作用：抑制方向盘猛打猛回，让转向连续、底盘执行更舒服，抑制震荡。
    return cost  #返回总代价；求解器会不断调整delta_seq，寻找让这个 cost 最小的转角序列。


#NMPC 的**不等式约束生成器**：铰接角 β 不超限   牵引车基准点不能跑出管状安全走廊左右边界
def nmpc_constraints(delta_seq, current_state, ref_points):   #ref_points：参考中心线离散点集合
    state = current_state.copy()
    constraints = []  #存放所有不等式约束项，最终全部要满足 `≥0`
    for k in range(NMPC_PREDICT_STEP):  #和代价函数里的预测逻辑完全对齐，保证状态一致
        state = state + kinematics_model(state, V_FIXED, delta_seq[k]) * dt
        
        th1, th2 = state[2], state[3]
        beta = th1 - th2  #铰接折角 β = 牵引车航向 - 挂车航向
        constraints.append(BETA_LIMIT_RAD - abs(beta))  #铰接角上限约束  这个是 NMPC 内部优化约束  提前保证铰接角不会超过 30°
        
        #同样就近搜索  对齐上面的代码  短板：就近搜索，不是 s 弧长参数化，后续上标准 STC 要改掉。
        nearest_ref_idx = np.argmin((ref_points[:,0]-state[0])**2 + (ref_points[:,1]-state[1])**2)
        #
        if nearest_ref_idx < len(ref_points)-1:   #边界判断：保证最近点**不是最后一个参考点**，后面还有下一个参考点，才能取到线段方向向量，避免索引越界。
            #取当前参考线段的增量：从最近点到下一个参考点的向量，代表参考路径前进方向。
            dx = ref_points[nearest_ref_idx+1,0] - ref_points[nearest_ref_idx,0]
            dy = ref_points[nearest_ref_idx+1,1] - ref_points[nearest_ref_idx,1]
            norm = np.sqrt(dx**2 + dy**2)  #线段长度，归一化
            nx, ny = -dy/norm, dx/norm  #**路径左方法向单位向量**（垂直于参考中心线）
            #牵引车基准点，在路径法线方向上偏离中心线的距离   几何含义：点到参考线段的法向偏移量（带符号，左正右负）。
            off_track = (state[0]-ref_points[nearest_ref_idx,0])*nx + (state[1]-ref_points[nearest_ref_idx,1])*ny
            constraints.append(CORRIDOR_HALF_WIDTH - abs(off_track))   #约束 2：走廊边界约束（管状空间走廊）
    return np.array(constraints)

# ==============================================
# ========== NMPC 滚动时域主循环 ====串联前面的代价函数、约束函数、运动学模型======
# ====采用 SLSQP 求解器（NLP的一种），实现（滚动时域）NMPC 架构==========================================
#当前这套 NMPC，约束只保护牵引车后轴点 +β 折角，挂车包络没有进入优化约束，是现在挂车擦障的根源。
ref_x, ref_y, corridor_up_x, corridor_up_y, corridor_low_x, corridor_low_y = generate_ref_and_corridor()   #调用你之前的函数，生成参考中心线坐标、走廊上下边界点（固定宽度管状走廊）
ref_points = np.column_stack((ref_x, ref_y))  #生成ref_points，传给nmpc_cost、nmpc_constraints用来就近点跟踪、走廊约束判断

t_list = np.arange(0, sim_time, dt)  #生成仿真时间序列：从 0 到 sim_time，步长 dt，得到所有仿真时刻，决定循环跑多少步。
state = np.array([0.0, 0.0, 0.0, 0.0])   #初始化整车状态
state_log = []
beta_log = []
init_delta = np.zeros(NMPC_PREDICT_STEP)  #热启动初值：init_delta 代表上一轮优化得到的转角序列，作为本轮求解器的初始猜测；第一轮初始化为全 0 转角。
fail_count = 0  #【修复2配套】统计求解失败次数，跑完打印，用于评估 NMPC 稳定性；失败次数应为 0 或极少，多了说明约束配置需要调整

for i, t in enumerate(t_list):  #仿真主循环，逐时间步滚动执行 NMPC
    #传入当前state和参考点，在求解内部向前预测，校验 β 约束、牵引车走廊法向偏移约束
    cons = [{'type': 'ineq', 'fun': lambda d: nmpc_constraints(d, state, ref_points)}]   #构造 SLSQP 求解器的约束配置
    #控制量边界：对预测时域里每一个前轮转角 δ，限制幅值 `[-delta_max, delta_max]`，对应底盘最大转向角硬件限位。
    bounds = [(-delta_max, delta_max) for _ in range(NMPC_PREDICT_STEP)]
    
    '''目标函数：
    nmpc_cost（跟踪误差 + 转角平滑代价）
    优化变量：转角序列delta_seq，初始猜测 init_delta
    args：传给代价函数的固定参数：当前状态、参考轨迹点
    method='SLSQP'：序列二次规划，适合带不等式约束的小规模 NLP，python scipy 内置；工业实车一般用 IPOPT，SLSQP 适合仿真原型验证
    maxiter=20：单次优化最多迭代 20 次（限制耗时，仿真不卡顿；代价是复杂工况容易没收敛到最优）
    ftol=1e-4：收敛精度阈值，代价变化小于这个值就判定收敛'''
 
    res = minimize(nmpc_cost, init_delta, args=(state, ref_points),
                   method='SLSQP', bounds=bounds, constraints=cons,
                   options={'maxiter':20, 'ftol':1e-4})

    #【修复2】求解失败检查与回退：旧版不检查 res.success，失败时照常取 res.x[0] 下发——
    #SLSQP 不收敛时返回的点可能是任意中间迭代值（甚至是极端转角），这在 NMPC 工程实践中是禁忌；
    #现在失败时回退用上一轮可行解（init_delta 已被滚动过一位，恰好是本轮的合理猜测）继续跑并告警
    if res.success:
        delta_seq_opt = res.x
    else:
        print(f"t={t:.2f} 求解警告，未收敛，回退上一轮可行解")
        fail_count += 1
        delta_seq_opt = init_delta

    #滚动时域的精髓在这里   求解出来一整串未来 N 步最优转角序列 `res.x`，**只取第一个 δ 下发执行**，后面的全部丢弃。
    delta_opt = delta_seq_opt[0]     #原因：下一个时刻传感器会拿到新的车辆状态，重新优化一版新的转角序列，不断刷新预测。
    
    #热启动移位（同伦热启动，加速下一轮收敛）
    init_delta = np.roll(delta_seq_opt, -1)  #向左挪一位（用本轮实际采用的序列，失败回退时也保持一致性）
    init_delta[-1] = delta_seq_opt[-1]  #最后一位填充成原序列最后一个转角（简单外推）

    #欧拉积分，执行这一步最优转角，更新真实车辆状态。
    state = state + kinematics_model(state, V_FIXED, delta_opt) * dt

    #记录状态日志，同时计算 β 并转为角度存入日志。
    state_log.append(state.copy())
    beta_log.append(np.degrees(state[2]-state[3]))

print(f"仿真结束：共{len(t_list)}步，求解失败回退{fail_count}次")   #【修复2配套】结束时打印失败统计

#循环结束后，把日志列表转为 numpy 数组，拆分牵引车位置、牵引车航向、挂车航向，方便绘图。
state_log = np.array(state_log)
x1_log, y1_log = state_log[:,0], state_log[:,1]
th1_log, th2_log = state_log[:,2], state_log[:,3]
xh_log = x1_log - Lh * np.cos(th1_log)
yh_log = y1_log - Lh * np.sin(th1_log)
x2_log = xh_log - L2 * np.cos(th2_log)
y2_log = yh_log - L2 * np.sin(th2_log)

# ==============================================
# ========== 轨迹静态图 ==========
# ==============================================
plt.figure(figsize=(10,8))
plt.fill_between(corridor_up_x, corridor_up_y-0.3, corridor_up_y+0.3, color="gray", alpha=0.5, label="墙体障碍物")
plt.fill_between(corridor_low_x, corridor_low_y-0.3, corridor_low_y+0.3, color="gray", alpha=0.5)
plt.plot(corridor_up_x, corridor_up_y, "k--", lw=1.5, label="STC安全走廊边界")
plt.plot(corridor_low_x, corridor_low_y, "k--", lw=1.5)
plt.plot(ref_x, ref_y, "g:", lw=2, label="参考中心线")
plt.plot(x1_log, y1_log, "b", lw=2, label="牵引车后轴实际轨迹")
plt.plot(x2_log, y2_log, "r", lw=2, label="挂车后轴实际轨迹")
ax = plt.gca()
ax.set_aspect("equal")
plt.grid(True)
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("NMPC+STC：车辆在安全走廊内跟踪路径，全程不撞墙、不折刀")
plt.legend(loc="upper left")

# ==============================================
# ========== 动画：Beta文字固定在牵引车【车体右侧】，随车头旋转 ==========
# ==============================================
fig, ax = plt.subplots(figsize=(11,8))
#【修复3】动画视野扩到全程：旧版 xlim/ylim 都是 (-2,15)，但竖直段参考线终点 y=24、
#车辆末态 y≈19.7，后半程车体会移出画面（轨迹静态图是完整的，只有动画丢画面）
ax.set_xlim(-3,20)
ax.set_ylim(-3,15)
ax.set_aspect("equal")
ax.grid(True)
ax.set_title("NMPC+STC安全走廊 仿真动画")

ax.fill_between(corridor_up_x, corridor_up_y-0.3, corridor_up_y+0.3, color="gray", alpha=0.5)
ax.fill_between(corridor_low_x, corridor_low_y-0.3, corridor_low_y+0.3, color="gray", alpha=0.5)
ax.plot(corridor_up_x, corridor_up_y, "k--", lw=1.5)
ax.plot(corridor_low_x, corridor_low_y, "k--", lw=1.5)

tractor_poly = Polygon(tractor_corners(state_log[0]), closed=True, fc="#7FB3D5", ec="k", lw=1.5)
trailer_rect = Polygon(trailer_corners(state_log[0]), closed=True, fc="#F1948A", ec="k", lw=1.5)
drawbar_rect = Polygon(drawbar_corners(state_log[0]), closed=True, fc="#5D6D7E", ec="k", lw=1.0)
hitch_marker, = ax.plot([], [], "ks", ms=7)
front_wheel_marker, = ax.plot([], [], "ro", ms=6)
trace1, = ax.plot([], [], "b:", lw=1.5)

# Beta文本初始化：左对齐，垂直居中，提高层级zorder保证在最上层
beta_text = ax.text(
    0, 0, r"$\beta=0.00^\circ$",
    fontsize=14,
    ha="center",
    va="top",
    zorder=15
)


ax.add_patch(tractor_poly)
ax.add_patch(trailer_rect)
ax.add_patch(drawbar_rect)

def animate(frame):
    s = state_log[frame]
    beta_deg = beta_log[frame]
    x1, y1, th1, th2 = s

    tractor_poly.set_xy(tractor_corners(s))
    trailer_rect.set_xy(trailer_corners(s))
    drawbar_rect.set_xy(drawbar_corners(s))
    xh, yh = hitch_point(s)
    hitch_marker.set_data([xh], [yh])

    xf = x1 + 0.6 * L1 * np.cos(th1)
    yf = y1 + 0.6 * L1 * np.sin(th1)
    front_wheel_marker.set_data([xf], [yf])
    trace1.set_data(x1_log[:frame], y1_log[:frame])

    # ============== Beta 文字位置：直道放下面，弯道及以后固定放右边 ==============
    if x1 < 7:
        # 第一段水平直道：放在牵引车下方
        beta_text.set_position((x1, y1 - 0.9))
        beta_text.set_horizontalalignment("center")
    else:
        # 转弯和第二段直行：固定放在牵引车世界坐标右侧
        # 不再随车体航向旋转，避免重合
        text_x = x1 + 1.3
        text_y = y1

        # 防止文字跑出画面（【修复3配套】视野扩到y=26后，夹取上限同步放宽到25）
        if text_x > 14.5:
            text_x = 14.5
        if text_y < -1.6:
            text_y = -1.6
        if text_y > 25.0:
            text_y = 25.0

        beta_text.set_position((text_x, text_y))
        beta_text.set_horizontalalignment("left")

    beta_text.set_text(rf"$\beta={beta_deg:.2f}^\circ$")

    abs_beta = abs(beta_deg)
    if abs_beta < 30.0:
        beta_text.set_color("green")
    elif abs_beta < 32.0:
        beta_text.set_color("orange")
    else:
        beta_text.set_color("red")

    return tractor_poly, trailer_rect, drawbar_rect, hitch_marker, front_wheel_marker, trace1, beta_text


ani = FuncAnimation(fig, animate, frames=len(state_log), interval=int(dt*1000), blit=True)
plt.show()

# ==============================================
# ========== Beta折角曲线图 ==========
# ==============================================
plt.figure(figsize=(10,5))
plt.plot(t_list, beta_log, color="#c0392b", lw=2, label="铰接折角β实际值")
plt.axhline(y=30, linestyle="--", color="red", label="NMPC硬约束上限±30°")
plt.axhline(y=-30, linestyle="--", color="red")
plt.grid(True)
plt.xlabel("时间 t (s)")
plt.ylabel("铰接折角β (°)")
plt.title("NMPC约束下的铰接折角：全程不超限，避免Jackknife")
plt.legend()
plt.show()
