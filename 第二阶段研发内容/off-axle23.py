import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.animation import FuncAnimation
from scipy.optimize import minimize

#一期在 scipy+SLSQP 框架内完成包络约束、s 参数化、速度联合优化，主要内容如下：
#P1：s 弧长参数化轨迹（替代 nearest 就近点搜索）
#s 弧长参数化沿着参考轨迹按行进路程 s 单调标定点位，替代基于欧式距离就近找点的方式，避免弯道场景下参考点跳变、时序错乱，是构建 Frenet 坐标系与 S-T 时空 STC 走廊的必要基础。
#####未开始#####P3：求解器替换 IPOPT（后期，SLSQP 先用来验证算法逻辑）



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
v_min = 0.2
delta_max = np.radians(30)               # 前轮转向角最大 ±30°
dt = 0.05
sim_time = 30                            # 第二阶段拉长仿真时间，完整跑完参考轨迹

# ==============================================
# ========== NMPC+STC参数配置 ======优化求解器的配置、代价权重、约束阈值====
# ==============================================

#NMPC 预测步数   控制器在每一个控制周期，向前**预测未来 8 个时间步**的车辆状态、轨迹、铰接角；
NMPC_PREDICT_STEP = 12  #搭配你的dt=0.05s，预测时域 = 8 × 0.05 = 0.4s；#通俗说：NMPC 只看往前 0.4 秒的轨迹来算最优转向；步数越大，看得越远、避障能力越强，但求解变量变多，求解变慢、更容易不收敛。
CORRIDOR_HALF_WIDTH = 1.2 #STC 走廊是以参考中心线为基准，左右各 1.2m，走廊总宽度 = 2.4m；  对应图里两条黑色虚线之间的距离基准；
########现在只是约束参考状态点不能跑出这个走廊，还没有把牵引车、挂车车体包络考虑进去，所以出现挂车角甩出去撞灰色障碍物的现象，和前面截图问题对应。
BETA_TARGET_RAD = np.radians(30) #就是你 NMPC 优化里面的**软约束目标上限**，NMPC 在优化时会尽量把铰接夹角控制在 ±30° 以内
BETA_HARD_LIMIT_RAD = np.radians(35) #兜底硬限位，防止超过机械极限
####后续版本可以改成速度 + 转向联合优化。###
V_FIXED = 1.0  #当前版本是定速 NMPC，不做速度规划，全程以 1m/s 匀速前进，只优化前轮转向角 delta；后续版本可以改成速度 + 转向联合优化。
#NMPC 目标函数：J = W_TRACK * 跟踪误差 + W_SMOOTH * 平滑代价
W_TRACK = 8.0  #权重越大，代表算法**越优先紧贴参考中心线走**，牺牲转向平滑性；权重小一点，会允许稍微偏离中心线，换更顺滑的转向。（修复：旧版2.0太弱，压不住β惩罚，车头允许大幅偏离中线）

#W_SMOOTH_DELTA这个值越大，NMPC 越倾向于缓慢、柔和地调整方向盘，抑制转角跳变，**β 就不容易出现尖峰、甩尾抖动**
W_SMOOTH_DELTA = 8.0  #前轮转向平滑权重（修复8：旧版3.0太弱压不住跟踪项，出弯后δ在±30°满舵间打摆）    惩罚**相邻时刻前轮转角 delta 的变化量**，也就是不让方向盘猛地打、猛地回。

W_SMOOTH_V = 0.8  #速度平滑权重 惩罚**相邻时刻速度 v 的变化量**，也就是不让油门猛踩、猛松。

#调大它，会优先保车速，代价是允许转向动作更激进、β 更容易炸；调小就可以优先保姿态平稳，允许速度慢一点。
W_V_REF = 0.6  #参考速度跟踪权重  惩罚当前预测速度和目标期望速度的偏差，尽量让车速贴近期望速度。
V_DES = 0.7   #期望参考速度（目标速度）  这是 NMPC 想要维持的理想行驶速度。
W_BETA_PENAL = 6.0 #新增：铰接角软惩罚权重，尽量贴近30°以内（修复8：旧版3.0太弱，出弯后β在30~35°徘徊不回落，β越早收敛回<30°，车头越早停止修正晃动）
W_ENVELOP_SOFT = 4.0 #新增：非危险包络点软惩罚权重


#-------------------新增一个工具函数：给一个 xy 点，求解它在参考路径上的 s（弧长）----------------
def get_s_from_xy(px, py, s_arr, x_arr, y_arr):
    """
    P1新增：给定笛卡尔坐标(px,py)，返回它在参考路径上对应的纵向弧长s（Frenet s）替代 np.argmin(dist) 就近搜索，解决弯道s跳变
    """
    # 先粗筛：找s数组里，距离该点最近的区间索引
    dist_all = np.hypot(x_arr - px, y_arr - py)
    idx0 = np.argmin(dist_all)
    idx0 = np.clip(idx0, 0, len(s_arr)-2)
    s0, s1 = s_arr[idx0], s_arr[idx0+1]
    x0, x1 = x_arr[idx0], x_arr[idx0+1]
    y0, y1 = y_arr[idx0], y_arr[idx0+1]
    # 线段 [idx0, idx0+1] 上做投影，得到投影点的s
    seg_len = np.hypot(x1-x0, y1-y0)
    if seg_len < 1e-6:
        return s0
    t = ((px - x0)*(x1 - x0) + (py - y0)*(y1 - y0)) / (seg_len**2)
    t = np.clip(t, 0.0, 1.0)
    s_proj = s0 + t * (s1 - s0)
    return s_proj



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
# ==========铰接牵引车仿真里的几何工具函数 ===可以写函数判断这个多边形和障碍物是否相交，解决你之前 “车头过去了挂车刮障碍物” 的痛点=======
# 1. 车体包络函数：计算**插销位置、牵引车四角、挂车四角、牵引杆四角坐标**（动画绘图 + 后续做包络碰撞检测用）
# 2. 路径 S 参数化工具：把 XY 平面的参考路径，转为弧长`s`，支持按`s`插值点位、求路径法向量（用来生成 STC 安全走廊左右边界）


#####挂车、牵引杆都是以这个插销作为基准原点，非常关键，off-axle 非同轴铰接的核心几何点
def hitch_point(state):   #插销（铰接点）坐标   从牵引车后轴中心点，沿着车头朝向的反方向（-cos(th1), -sin(th1)）后退 Lh，算出插销的世界 XY 坐标
    return (state[0] - Lh * np.cos(state[2]),
            state[1] - Lh * np.sin(state[2]))
    
    
#通用矩形四角生成器   牵引杆、挂车直接复用这个函数，不用重复写旋转平移代码
def rect_corners(ref, heading, length, width, offset):  #给一个基准点ref、矩形朝向heading、长宽、偏移量，输出**世界坐标系下矩形四个顶点**
    cx = ref[0] + offset * np.cos(heading)
    cy = ref[1] + offset * np.sin(heading)
    c, s = np.cos(heading), np.sin(heading)
    hl, hw = length/2, width/2
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([cx, cy])  #世界坐标系下矩形四个顶点

#牵引车本体四角   专门画牵引车车体包络，基准原点是牵引车后轴中心x1, y1
def tractor_corners(state):   ##牵引车不是以插销为中心，以后轴为基准，前后不对称，所以单独写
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


#挂车四角  这就是你仿真里红色挂车包络来源！后面做碰撞检测，就是拿这四个顶点和障碍物多边形求交
def trailer_corners(state):  
    return rect_corners(hitch_point(state),   #基准点：hitch_point(state)插销位置
                        state[3],  # 朝向：state[3] = th2，挂车自己的航向角，不是车头 th1
                        TRAILER_LEN, TRAILER_WID, 
                        -(DRAWBAR_LEN + TRAILER_LEN/2))  #从插销**沿着挂车朝向的反方向**，把挂车中心放到挂车本体中间，插销在挂车前方（牵引杆连接）

#牵引杆（拉杆）四角
def drawbar_corners(state):
    return rect_corners(hitch_point(state), state[3],
                        DRAWBAR_LEN, DRAWBAR_WID, -DRAWBAR_LEN/2)


###################################################################################### 
'''Frenet（S-T）坐标系：沿着参考路径建立的随路坐标系，不再用地图上 x、y 定位，改用「沿着路线走了多远 s + 离路线中心线偏左 / 右多少 n来定位
STC（S-T Corridor，时空走廊）就是在 S-T 平面做的.横轴 s（路程）、纵轴 t（时间），障碍物不再是 XY 里的多边形，被投影到 S-T 平面变成禁止进入的矩形区域，我们规划轨迹要落在可行的凸走廊里面。

目前这个版本的代码是用的：**S-N（Frenet 静态走廊）**：只看空间，`s(路程)+n(侧向)`，就是你当前代码里的管状安全走廊，不考虑时间，是静态的；适合静态障碍物；
'''
#计算路径弧长 s      ###np.diff：相邻两点之间的欧式距离 ds
def calc_s_along_path(x, y):   #就是把原来一串 (x,y)的参考线，算出每一点对应的 s，完成 XY → S 的转换，是 Frenet 变换的第一步
    ds = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    s = np.zeros_like(x)
    s[1:] = np.cumsum(ds)   #累加距离，得到弧长s
    return s   #路径起点；s 越大代表沿着路径走得越远

#反向映射，知道 s，就能换回地图上的 xy 坐标，方便绘图、给底盘下发点位。
def interp_xy_from_s(s_query, s_arr, x_arr, y_arr):  
    xq = np.interp(s_query, s_arr, x_arr)  #给一个路程`s_query`，在 s 数组里插值，拿到路径上对应的 (x,y) 点。
    yq = np.interp(s_query, s_arr, y_arr)
    return xq, yq   #NMPC 预测时域里，根据 s 快速拿到参考点，不用每次遍历搜索最近点。

#拿到路径在 s 处的切向、法向。切向量是沿着路径往前走；法向量垂直路径，用来向左右两侧偏移，画出安全走廊的上下 / 左右边界，就是你 STC 静态管状走廊的基础。
def get_path_normal_at_s(s_query,    # s_query：我们想要查询的弧长s（Frenet里面的纵向s）
                         s_arr,    # s_arr：整条参考路径每个采样点对应的弧长数组
                         x_arr, y_arr):     ## x_arr,y_arr：参考路径采样点的全局笛卡尔坐标
    idx = np.clip(np.searchsorted(s_arr, s_query)-1, 0, len(s_arr)-2)
    dx = x_arr[idx+1] - x_arr[idx]
    dy = y_arr[idx+1] - y_arr[idx]
    norm = np.hypot(dx, dy)
    tx, ty = dx/norm, dy/norm    #tx, ty**切向量**（沿着路径前进方向）
    nx, ny = -ty, tx    #切向量逆时针旋转 90° = **法向量（垂直路径侧向）**
    return nx, ny   #这就是你 STC 走廊的左右边界生成依赖！

#【修复bug5】逐点Frenet横向偏移：每个包络点用自己的最近参考点+该点法向做投影
#旧版用【牵引车】的最近参考点+法向去算挂车尾角偏移：R=4m弯道上尾角在3m外，
#法向偏差40°+，约束算出来的偏移量是错的，走廊约束形同虚设
def lateral_offset_of_point(px, py, s_arr, x_arr, y_arr):
    #对该点找它【自己】的最近参考点索引
    idx = np.argmin((x_arr - px)**2 + (y_arr - py)**2)
    idx = min(idx, len(x_arr)-2)   #防止取到最后一个点，下一索引越界
    #用该参考段的切向→法向
    dx = x_arr[idx+1] - x_arr[idx]
    dy = y_arr[idx+1] - y_arr[idx]
    norm = np.hypot(dx, dy)
    nx, ny = -dy/norm, dx/norm
    #点到最近参考点的向量投影到法向 = 横向偏移（带符号，左正右负）
    off_track = (px - x_arr[idx])*nx + (py - y_arr[idx])*ny
    return off_track

# ==============================================
# ========== STC安全走廊生成 ==========
#生成一条由【直道 + 90° 圆弧弯 + 长直上坡】组成的参考中心线，再沿着中心线，按道路走向，左右偏移，生成 STC 安全走廊的两条边界线，专门给NMPC+STC 仿真用
def generate_ref_and_corridor():
    # ========== 第一段路径：水平直道，从(0,0)走到(8,0) ==========
    seg1_x = np.linspace(0, 8, 100)  #x 从 0 走到 8，y 全部 = 0，一共 100 个采样点；就是底部水平直道。
    seg1_y = np.zeros_like(seg1_x)

    # ========== 第二段路径：R=4m，90°左转圆弧（向右走→向上转弯） ==========
    R_arc = 4.0 #极坐标转笛卡尔：圆心在 (8,4)；角度从 0 到 π/2（0°→90°）
    theta_arc = np.linspace(0, np.pi/2, 100)
    seg2_x = 8 + R_arc * np.sin(theta_arc)
    seg2_y = R_arc * (1 - np.cos(theta_arc))

    # ========== 第三段路径：竖直向上的直道 ==========
    seg3_x = np.full(100, 8+R_arc)
    seg3_y = np.linspace(R_arc, R_arc+20, 100) #这里就是控制竖直段能跑多高的地方

    # 把三段路径拼接成一整条参考轨迹 ref
    #【修复7】去重拼接：旧版直接concatenate，段连接点重复（(8,0)和(12,4)各出现两次），
    #重复点间dx=dy=0，除零产生NaN，污染法向计算和SLSQP约束值→弯道段批量求解失败的元凶
    ref_x = np.concatenate([seg1_x, seg2_x[1:], seg3_x[1:]])   #每段去掉首点再拼接
    ref_y = np.concatenate([seg1_y, seg2_y[1:], seg3_y[1:]])

    # 计算整条路径每个采样点对应的累积弧长 s_ref（Frenet的s轴）  *Frenet 的精髓：*把二维平面位置，解耦成沿着路径的纵向 s + 垂直路径的横向 l**。
    s_ref = calc_s_along_path(ref_x, ref_y)

    ####循环生成安全走廊左右边界（重点！）###
    corridor_upper_x, corridor_upper_y = [], []
    corridor_lower_x, corridor_lower_y = [], []
    #定义两个列表，用来存走廊上边界、下边界的坐标。

    #这一步的作用： 沿着参考中心线，逐段计算路径侧向的法向，给中心线上每一个点，向左右两侧横向偏移固定宽度，批量算出 STC 管状安全走廊的两条边界点坐标。
    for i in range(len(ref_x)-1):  #是离线生成静态安全走廊轮廓的核心循环。
        dx = ref_x[i+1] - ref_x[i]
        dy = ref_y[i+1] - ref_y[i]
        
        norm = np.sqrt(dx**2 + dy**2)  #这一小段线段的欧式长度
        tx, ty = dx/norm, dy/norm  #tx, ty：切向单位向量，沿着路径前进方向。
        
        nx, ny = -ty, tx   #核心几何：切向向量逆时针旋转 90°，得到【左侧法向单位向量】（垂直于路径走向）
        
        # 向【左侧法向】偏移 +半宽 → upper边界
        corridor_upper_x.append(ref_x[i] + CORRIDOR_HALF_WIDTH * nx)
        corridor_upper_y.append(ref_y[i] + CORRIDOR_HALF_WIDTH * ny)
        # 向【左侧法向】偏移 -半宽，等价于往右侧反向偏移 → lower边界
        corridor_lower_x.append(ref_x[i] - CORRIDOR_HALF_WIDTH * nx)
        corridor_lower_y.append(ref_y[i] - CORRIDOR_HALF_WIDTH * ny)

    # 返回：参考路径xy、弧长s、走廊两条边界
    return ref_x, ref_y, s_ref, np.array(corridor_upper_x), np.array(corridor_upper_y), np.array(corridor_lower_x), np.array(corridor_lower_y)

# ==============================================
# ========== NMPC代价与约束 ==========
# ==============================================
#给预测出来的轨迹打分，分数越小越好；求解器会不断调整前轮转角序列、速度序列，最小化这个 cost
def nmpc_cost(var_seq, current_state, s_ref, ref_x, ref_y):  
    n = NMPC_PREDICT_STEP
    delta_seq = var_seq[:n]  #delta_seq：待评估的控制序列，`[δ₀, δ₁, ..., δ_{N-1}]`，也就是未来 N 步前轮转角，是优化变量
    v_seq = var_seq[n:]   # v_seq：待评估的控制序列，`[v₀, v₁, ..., v_{N-1}]`，也就是未来 N 步速度，是优化变量

#current_state：当前车辆状态 `[x1,y1,th1,th2]`（牵引车位置航向、挂车航向）
#ref_points：参考轨迹点数组（ref_x,ref_y），NMPC 要跟踪的中心线。
    state = current_state.copy()  #复制当前真实状态，作为预测时域的初始值，不能直接改原始 current_state
    cost = 0.0
    for k in range(NMPC_PREDICT_STEP):   #循环：向前预测 NMPP 预测步长 N 步
        vk = v_seq[k]
        dk = delta_seq[k]
        state = state + kinematics_model(state, vk, dk) * dt   ## 用重载铰接运动学模型向前积分，预测下一步状态
        
# ---------------- 删除找参考路径（这里是短板：笛卡尔最近点搜索，不是s弧长查询） ----------------
        #删除这几段 dist = np.sqrt((ref_x - state[0])**2 + (ref_y - state[1])**2)
        # nearest_ref_idx = np.argmin(dist)
        # s_near = s_ref[nearest_ref_idx]
        # x_ref, y_ref = interp_xy_from_s(s_near, s_ref, ref_x, ref_y)
 # ====================== P1改动：s弧长参数化，替代笛卡尔就近搜索 ======================
        # 取牵引车后轴中心点，求解它在参考路径上对应的s
        x_c, y_c = state[0], state[1]
        s_query = get_s_from_xy(x_c, y_c, s_ref, ref_x, ref_y)
        # 通过s插值得到参考中心线点位
        x_ref, y_ref = interp_xy_from_s(s_query, s_ref, ref_x, ref_y)
        # 通过s查询路径法向量（整条走廊的侧向基准方向）
        nx, ny = get_path_normal_at_s(s_query, s_ref, ref_x, ref_y)
# =====================================================================================       
        # 1. 跟踪误差代价：让牵引车尽量贴参考中心线走
        cost += W_TRACK * ((state[0]-x_ref)**2 + (state[1]-y_ref)**2)
        ## 2. 速度跟踪代价：尽量维持目标速度V_DES
        cost += W_V_REF * (vk - V_DES)**2
        
########## 【修复1】β软惩罚项改单侧：只罚超过30°的部分###############
#旧版双侧惩罚 (|β|-30°)² 在 β=0（正常直行）时代价最大（≈3.29/步），
#β=30°时代价为0——求解器会主动打方向把挂车折到30°，这是轨迹畸变的第一根源
        th1, th2 = state[2], state[3]
        beta = th1 - th2
        cost += W_BETA_PENAL * np.maximum(np.abs(beta) - BETA_TARGET_RAD, 0.0)**2   #**只有 β 超过 30° 才加代价，小于 30° 时惩罚 = 0，求解器不会主动去推高 β**；
        
#转向平滑代价：抑制转角剧烈跳动，保护阿克曼底盘执行器；          
        if k > 0:
            cost += W_SMOOTH_DELTA * (delta_seq[k] - delta_seq[k-1])**2   #作用：抑制方向盘猛打猛回，让转向连续、底盘执行更舒服，抑制震荡。
            cost += W_SMOOTH_V * (v_seq[k] - v_seq[k-1])**2    #作用：抑制方向盘猛打猛回，让转向连续、底盘执行更舒服，抑制震荡。
       
       #软约束特点：**不是强制不能超，超了只是代价暴涨，求解器优先避开；极端情况下依然可能突破**
        #新增：车体包络（牵引车+挂车非危险角）软惩罚，穿出走廊会增加代价，非危险包络点，软惩罚，不做强约束
        #【修复2】角点顺序：rect_corners里 local=[[-hl,-hw],[hl,-hw],[hl,hw],[-hl,hw]]，
        #索引0,3是-x方向（挂车尾端）两角=甩尾剐蹭点；索引1,2是+x方向（朝插销前端）两角
        #旧版把前端角[[1,2]]当危险点、尾角[[0,3]]当安全点，正好放反了
        tractor_pts = tractor_corners(state)
        trailer_pts = trailer_corners(state)
        #危险点（硬约束）：挂车尾端两角[[0,3]]；软惩罚：其余角
        safe_pts = np.vstack([tractor_pts, trailer_pts[[1,2]]])   #挂车前端角 + 牵引车全部角，只加软惩罚
        for (px, py) in safe_pts:
            ##【修复5】每个包络点用自己的最近参考点做法向投影（逐点Frenet）
            off_track = lateral_offset_of_point(px, py, s_ref, ref_x, ref_y)
            ## 逻辑：只有超出走廊边界才会加惩罚，在走廊里面over=0，无惩罚（软约束，允许轻微越界，只是扣分）
            over = np.maximum(np.abs(off_track) - CORRIDOR_HALF_WIDTH, 0.0)
            cost += W_ENVELOP_SOFT * over**2
    return cost  #返回总代价；求解器会不断调整delta_seq，寻找让这个 cost 最小的转角序列.


#这是**NMPC 的不等式约束构建函数**，和代价函数 `nmpc_cost` 成对使用：（硬约束，必须满足）  
# 1、铰接角 β 不超限  2、 挂车最危险的两个外角，横向不能跑出静态安全走廊边界（防剐蹭）
def nmpc_constraints(var_seq, current_state, s_ref, ref_x, ref_y):   #ref_points：参考中心线离散点集合
    n = NMPC_PREDICT_STEP
    delta_seq = var_seq[:n]
    v_seq = var_seq[n:]
    state = current_state.copy()
    constraints = []  #存放所有不等式约束项，最终全部要满足 `≥0`
    
    for k in range(NMPC_PREDICT_STEP):  ## 沿着预测时域一步步向前推演状态   和代价函数里的预测逻辑完全对齐，保证状态一致
        vk = v_seq[k]
        dk = delta_seq[k]
        state = state + kinematics_model(state, vk, dk) * dt
        
        # ========= 约束1：铰接折角β硬上限约束 =========
        th1, th2 = state[2], state[3]
        beta = th1 - th2  #铰接折角 β = 牵引车航向 - 挂车航向
        # 修改：这里只用35°作为兜底硬约束，30°放到代价软惩罚
        constraints.append(BETA_HARD_LIMIT_RAD - abs(beta))  
        # ===================== P1改动：统一用牵引车中心点的s来取法向 =====================
        x_c, y_c = state[0], state[1]
        s_query = get_s_from_xy(x_c, y_c, s_ref, ref_x, ref_y)
        x_ref, y_ref = interp_xy_from_s(s_query, s_ref, ref_x, ref_y)
        nx, ny = get_path_normal_at_s(s_query, s_ref, ref_x, ref_y)
        # =================================================================================
        # ========= 约束2：危险包络点的走廊边界硬约束 =========
        tractor_pts = tractor_corners(state)
        trailer_pts = trailer_corners(state)
        #【修复2】挂车尾端两角（索引0,3）才是甩尾剐蹭危险点；旧版[[1,2]]是前端角，保护错了位置
        danger_pts = trailer_pts[[0,3]]
        #【修复3】恢复牵引车硬走廊约束：tractor_corners里索引2,3是车头两角（最容易冲出通道的部位）
        #旧版删掉了牵引车硬约束，配合弱跟踪权重，车头出走廊几乎不付代价
        danger_pts = np.vstack([danger_pts, tractor_pts[[2,3]]])

        for (px, py) in danger_pts:
            #【修复5】每个包络点独立做Frenet投影，用自己所在位置的路径法向
            off_track = lateral_offset_of_point(px, py, s_ref, ref_x, ref_y)
            # 约束：走廊半宽 - |横向偏移| ≥ 0      等价： |off_track| ≤ CORRIDOR_HALF_WIDTH
            constraints.append(CORRIDOR_HALF_WIDTH - abs(off_track))
    return np.array(constraints)

# ==============================================
# ========== NMPC 滚动时域主循环 ====串联前面的代价函数、约束函数、运动学模型======
# ====预测窗口内一整串前轮转角 δ + 一整串速度 v，不再是之前定速只优化转向；用 SLSQP 求解，滚动执行 + 热启动，跑完记录全车轨迹用于画图。
ref_x, ref_y, s_ref, corridor_up_x, corridor_up_y, corridor_low_x, corridor_low_y = generate_ref_and_corridor()   #调用你之前的函数，生成参考中心线坐标、走廊上下边界点（固定宽度管状走廊）

t_list = np.arange(0, sim_time, dt)  #生成仿真时间序列：从 0 到 sim_time，步长 dt，得到所有仿真时刻，决定循环跑多少步。
state = np.array([0.0, 0.0, 0.0, 0.0])   #初始化整车状态
state_log = []  #存每一帧完整整车状态
beta_log = []  #单独存铰接角 β（角度制，方便绘图看折刀风险）
#联合优化变量的初始猜测值（热启动初值）    前半段：N 个预测步的前轮转角 δ 序列，初始全部 = 0（直行，不打方向）    半段：N 个预测步的速度 v 序列，初始全部 = V_DES（期望速度）  
init_var = np.hstack([np.zeros(NMPC_PREDICT_STEP), np.full(NMPC_PREDICT_STEP, V_DES)])

bounds = []   #给求解器设置每个优化变量的上下限（硬件边界约束）
for _ in range(NMPC_PREDICT_STEP):
    bounds.append((-delta_max, delta_max))  #（前轮机械转向限位，单位 rad）
for _ in range(NMPC_PREDICT_STEP):
    bounds.append((v_min, v_max))   #（底盘最小、最大车速）

fail_count = 0  #【修复6配套】统计求解失败次数，跑完打印，用于评估NMPC稳定性

for i, t in enumerate(t_list):  #仿真主循环，逐时间步滚动执行 NMPC ，每一帧都重新求解一次优化问题
    #传入当前state和参考点，在求解内部向前预测，校验 β 约束、牵引车、挂车危险包络顶点（尾端两角+车头两角）不能跑出安全走廊
    cons = [{'type': 'ineq', 'fun': lambda v: nmpc_constraints(v, state, s_ref, ref_x, ref_y)}]   #构造 SLSQP 求解器的约束配置
    #控制量边界：对预测时域里每一个前轮转角 δ，限制幅值 `[-delta_max, delta_max]`，对应底盘最大转向角硬件限位。



#----------------------------------------------------------------------------
    '''目标函数：
    nmpc_cost（跟踪误差 + 转角平滑 + 速度跟踪、速度平滑代价）
    优化变量：转角序列delta_seq，初始猜测 init_delta
    args：传给代价函数的固定参数：当前状态、参考轨迹点
    method='SLSQP'：序列二次规划，适合带不等式约束的小规模 NLP，python scipy 内置；工业实车一般用 IPOPT，SLSQP 适合仿真原型验证
    maxiter=40：单次优化最多迭代 40 次（限制耗时，仿真不卡顿；代价是复杂工况容易没收敛到最优）
    ftol=1e-4：收敛精度阈值，两次迭代代价函数变化量小于这个值，就认为找到最优解'''
 
    res = minimize(nmpc_cost, init_var, args=(state, s_ref, ref_x, ref_y),
                   method='SLSQP', bounds=bounds, constraints=cons,
                   options={'maxiter':60, 'ftol':1e-4})   #上面的NMPC_PREDICT_STEP修改之后，这里也需要修改
    
    if res.success:
        var_opt = res.x
    else:
        #【修复6】求解失败时不再盲目下发坏解：回退用上一轮可行解（已滚动一位的init_var）继续跑
        #旧版照常取res.x[0]（可能是极端转角），配合缺失的牵引车硬约束直接冲出通道
        print(f"t={t:.2f} 求解警告，未收敛，回退上一轮可行解")
        fail_count = fail_count + 1
        var_opt = init_var   #init_var此刻就是上一轮解左移一位的结果，恰好是本轮的合理猜测


##滚动时域的精髓在这里   求解出来一整串未来 N 步最优转角序列 `res.x`，**只取第一个 δ 下发执行**，后面的全部丢弃。
#原因：下一个时刻传感器会拿到新的车辆状态，重新优化一版新的转角序列，不断刷新预测。
    delta_opt = var_opt[0]
    v_opt = var_opt[NMPC_PREDICT_STEP]


    #【修复4】热启动：δ、v是拼接在一个向量里的两段变量，必须分开roll再拼接
    #旧版对整个24维向量整体roll：最后一个δ的位置被填进了v₀(≈0.7，远超30°转角限界)，
    #下一轮求解器从一个被污染的初值出发，容易不收敛
    d_old = var_opt[:NMPC_PREDICT_STEP]
    v_old = var_opt[NMPC_PREDICT_STEP:]
    d_new = np.roll(d_old, -1)
    d_new[-1] = d_old[-1]
    #【修复8】热启动衰减：roll后对δ序列乘0.7衰减，末位补0（直行中性值）
    #根因：出弯后某步δ打到±30°满舵，roll把满舵值原样带进下一轮初值，
    #SLSQP从满舵初值出发倾向继续满舵→过冲→反向满舵→极限环（车头左右晃、β大幅摆动）
    #衰减后初值温和，求解器每轮从"接近直行"重新评估，斩断振荡传播链
    d_new = 0.7 * d_new
    d_new[-1] = 0.0
    v_new = np.roll(v_old, -1)
    v_new[-1] = v_old[-1]
    init_var = np.hstack([d_new, v_new])
    ###保证转角初值、速度初值各自滚动，互不串值，热启动初值合理，收敛性明显变好。
    
    #欧拉积分，执行这一步最优转角，更新真实车辆状态。
    state = state + kinematics_model(state, v_opt, delta_opt) * dt
    
    #记录状态日志，同时计算 β 并转为角度存入日志。
    state_log.append(state.copy())
    beta_log.append(np.degrees(state[2]-state[3]))

print(f"仿真结束：共{len(t_list)}步，求解失败回退{fail_count}次")   #【修复6配套】失败次数应该为0或极少，多了说明约束配置需要再调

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
plt.title("升级版本：包络约束+联合速度NMPC+S参数化STC")
plt.legend(loc="upper left")

# ==============================================
# ========== 动画：Beta文字固定在牵引车【车体右侧】，随车头旋转 ==========
# ==============================================
fig, ax = plt.subplots(figsize=(11,8))
ax.set_xlim(-2,20)
ax.set_ylim(-2,20)
ax.set_aspect("equal")
ax.grid(True)
ax.set_title("升级版NMPC：牵引车+挂车包络全部约束在走廊内")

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
    yf = y1 + 0.6 * np.sin(th1)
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

        # 防止文字跑出画面
        if text_x > 13.5:
            text_x = 13.5
        if text_y < -1.6:
            text_y = -1.6
        if text_y > 9.2:
            text_y = 9.2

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
plt.axhline(y=30, linestyle="--", color="red", label="NMPC软目标上限±30°")
plt.axhline(y=-30, linestyle="--", color="red")
plt.axhline(y=35, linestyle=":", color="darkred", label="机械兜底硬限位±35°")
plt.axhline(y=-35, linestyle=":", color="darkred")
plt.grid(True)
plt.xlabel("时间 t (s)")
plt.ylabel("铰接折角β (°)")
plt.title("升级版本：包络约束下铰接折角时序曲线")
plt.legend()
plt.show()
