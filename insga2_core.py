import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
from dataclasses import dataclass
import copy

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


@dataclass
class OptimizationConfig:
    """优化配置参数"""
    # === 核心优化参数 ===
    pop_size: int = 100
    max_gen: int = 100
    n_segments: int = 12

    pc: float = 0.9
    pm: float = 0.15  # 略微提高变异率

    # === 成本参数 ===
    hfo_price: float = 0.55
    mdo_price: float = 0.70
    daily_cost: float = 27500

    planning_horizon: int = 24
    time_step: float = 1.0

    # === 约束参数 ===
    max_wave_height: float = 8.0
    max_wind_speed: float = 25.0
    max_turn_angle: float = 45.0
    min_water_depth: float = 20.0

    # === 惩罚参数（降低量级，避免淹没真实目标）===
    penalty_land: float = 1e4  # 降低：原来1e6
    penalty_depth: float = 5e3  # 降低：原来5e5
    penalty_wave: float = 100   # 降低：原来1000
    penalty_wind: float = 100
    penalty_severe: float = 50
    penalty_turn: float = 10    # 降低：原来50
    penalty_distance: float = 50  # 降低：原来100

    # === 线段检测配置 ===
    segment_check_interval: int = 3
    enable_segment_check: bool = True
    enable_cache: bool = True

    # === 新增：约束处理参数 ===
    use_epsilon_constraint: bool = True  # 启用ε约束方法
    epsilon_init: float = 1e6  # 初始ε值（宽松）
    epsilon_final: float = 0.0  # 最终ε值（严格）


config = OptimizationConfig()


class Individual:
    """优化个体"""

    def __init__(self, n_vars: int):
        self.n_vars = n_vars
        self.genes = np.zeros(n_vars)

        # === 关键修复：分离真实目标与约束违反度 ===
        self.objectives = np.zeros(2)  # [真实成本, 真实时间]
        self.raw_objectives = np.zeros(2)  # 不含惩罚的原始目标
        self.constraint_violation = 0.0  # 约束违反度（独立存储）

        self.rank = 0
        self.crowding_distance = 0.0
        self.domination_count = 0
        self.dominated_solutions = []
        self.route_info = {
            'positions': [], 'speeds': [], 'fuel_consumption': 0.0,
            'total_distance': 0.0, 'total_time': 0.0, 'total_cost': 0.0,
            'penalty': 0.0, 'penalty_details': [], 'final_distance_to_goal': 0.0,
            'collision_count': 0,
        }

    def dominates(self, other, epsilon: float = 0.0) -> bool:
        # 判断可行性（考虑ε容忍度）
        self_feasible = self.constraint_violation <= epsilon
        other_feasible = other.constraint_violation <= epsilon

        # 规则1：可行解支配不可行解
        if self_feasible and not other_feasible:
            return True
        if not self_feasible and other_feasible:
            return False

        # 规则2：两个都不可行，约束违反小的更优
        if not self_feasible and not other_feasible:
            return self.constraint_violation < other.constraint_violation

        # 规则3：两个都可行，按Pareto支配判断（使用raw_objectives）
        better = False
        for i in range(len(self.raw_objectives)):
            if self.raw_objectives[i] > other.raw_objectives[i]:
                return False
            elif self.raw_objectives[i] < other.raw_objectives[i]:
                better = True
        return better


class RouteProblem:
    """航线优化问题（修复版）"""

    def __init__(self, start_pos, end_pos, weather_model, ship_model,
                 start_time_idx=0, grid_processor=None, n_segments=None):
        self.start_pos = start_pos
        self.end_pos = end_pos
        self.weather_model = weather_model
        self.ship_model = ship_model
        self.start_time_idx = start_time_idx
        self.grid_processor = grid_processor
        self.n_segments = n_segments if n_segments else config.n_segments

        self.base_heading = self._calc_heading(start_pos, end_pos)
        self.total_distance_nm = self._calc_distance(start_pos, end_pos)

        # 计算合理的目标航速（用于初始化引导）
        self.target_speed = min(18.0, max(14.0, self.total_distance_nm / (self.n_segments * config.time_step)))

        # 缓存
        self._weather_cache = {}
        self._collision_cache = {}
        self._cache_hits = 0
        self._cache_misses = 0

        print(f"航线问题初始化:")
        print(f"  起点: {start_pos}, 终点: {end_pos}")
        print(f"  基准航向: {self.base_heading:.1f}°")
        print(f"  直线距离: {self.total_distance_nm:.0f}nm")
        print(f"  航段数: {self.n_segments}")
        print(f"  目标航速: {self.target_speed:.1f}节")

        if self.grid_processor:
            print(f"  ✓ 双栅格系统已启用")
        else:
            print(f"  ⚠ 警告: 未启用GEBCO检测！")

    def _calc_heading(self, p1, p2):
        lat_avg = np.radians((p1[1] + p2[1]) / 2)
        dx = (p2[0] - p1[0]) * np.cos(lat_avg)
        dy = p2[1] - p1[1]
        return np.degrees(np.arctan2(dx, dy)) % 360

    def _calc_distance(self, p1, p2):
        lat_avg = np.radians((p1[1] + p2[1]) / 2)
        dx = (p2[0] - p1[0]) * 60 * np.cos(lat_avg)
        dy = (p2[1] - p1[1]) * 60
        return np.sqrt(dx ** 2 + dy ** 2)

    def _get_weather_cached(self, lon, lat, time_idx, heading):
        """带缓存的气象数据获取"""
        key = (round(lon, 2), round(lat, 2), time_idx)

        if config.enable_cache and key in self._weather_cache:
            self._cache_hits += 1
            return self._weather_cache[key]

        self._cache_misses += 1

        try:
            spd, fuel_r, weather, safe = self.weather_model.calculate_speed_and_fuel(
                18.0, lat, lon, time_idx, heading)
            if not safe:
                spd = min(spd, 14.0)
            elif weather['wave_height'] > 4 or weather['wind_speed'] > 15:
                spd = min(spd, 16.0)
        except:
            spd = 16.0
            fuel_r = self.ship_model.get_fuel_rate(spd)
            weather = {'wind_speed': 10, 'wave_height': 2}

        result = (spd, fuel_r, weather)

        if config.enable_cache:
            self._weather_cache[key] = result

        return result

    def check_segment_collision(self, lon1: float, lat1: float,
                                lon2: float, lat2: float) -> Tuple[bool, str]:
        """检查航段是否碰撞障碍物"""
        if not self.grid_processor:
            return False, ""

        if not self.grid_processor.is_navigable(lon2, lat2):
            return True, "终点障碍"

        if config.enable_segment_check:
            if not self.grid_processor.is_segment_navigable(
                    lon1, lat1, lon2, lat2,
                    check_interval=config.segment_check_interval
            ):
                return True, "航段穿越障碍"

        return False, ""

    def evaluate(self, ind, debug=False):
        headings = ind.genes
        n = len(headings)
        pos = np.array(self.start_pos, dtype=float)

        total_cost = total_time = total_fuel = total_dist = 0.0
        penalty = 0.0
        penalty_details = []
        positions = [tuple(pos)]
        speeds = []
        collision_count = 0

        for i in range(n):
            t_idx = self.start_time_idx + i
            h = headings[i]

            if self.weather_model.data_loader and t_idx >= self.weather_model.data_loader.n_times:
                break

            spd, fuel_r, weather = self._get_weather_cached(pos[0], pos[1], t_idx, h)
            spd = max(min(spd, 22.0), 10.0)
            seg_dist = spd * config.time_step

            # 计算下一位置
            cos_lat = max(np.cos(np.radians(pos[1])), 0.1)
            h_rad = np.radians(h)
            dx = seg_dist * np.sin(h_rad) / (60 * cos_lat)
            dy = seg_dist * np.cos(h_rad) / 60
            next_pos = np.array([pos[0] + dx, pos[1] + dy])

            # 碰撞检测
            is_collision, collision_msg = self.check_segment_collision(
                pos[0], pos[1], next_pos[0], next_pos[1]
            )

            if is_collision:
                penalty += config.penalty_land
                collision_count += 1
                penalty_details.append(f"段{i}:{collision_msg}")

            # 气象约束
            if weather['wave_height'] > config.max_wave_height:
                penalty += config.penalty_wave * (weather['wave_height'] - config.max_wave_height)
            if weather['wind_speed'] > config.max_wind_speed:
                penalty += config.penalty_wind * (weather['wind_speed'] - config.max_wind_speed)

            # 转向角约束
            if i > 0:
                turn = abs(headings[i] - headings[i - 1])
                turn = min(turn, 360 - turn)
                if turn > config.max_turn_angle:
                    penalty += config.penalty_turn * (turn - config.max_turn_angle)

            # 累计成本（真实成本，不含惩罚）
            seg_fuel = fuel_r * seg_dist
            seg_cost = seg_fuel * (config.hfo_price * 0.85 + config.mdo_price * 0.15) + \
                       config.time_step * config.daily_cost / 24

            total_cost += seg_cost
            total_time += config.time_step
            total_fuel += seg_fuel
            total_dist += seg_dist

            pos = next_pos
            positions.append(tuple(pos))
            speeds.append(spd)

        # 终点距离惩罚
        final_dist = self._calc_distance(tuple(pos), self.end_pos)
        if final_dist > 50:
            penalty += config.penalty_distance * final_dist
            penalty_details.append(f"距终点:{final_dist:.0f}nm")

        # === 关键修复：分离存储 ===
        ind.raw_objectives[0] = total_cost  # 真实成本（无惩罚）
        ind.raw_objectives[1] = total_time  # 真实时间（无惩罚）

        # objectives 保持兼容（可视化等可能用到）
        ind.objectives[0] = total_cost + penalty
        ind.objectives[1] = total_time + penalty / 10000

        ind.constraint_violation = penalty  # 独立存储约束违反度

        ind.route_info = {
            'positions': positions,
            'speeds': speeds,
            'fuel_consumption': total_fuel,
            'total_distance': total_dist,
            'total_time': total_time,
            'total_cost': total_cost,
            'penalty': penalty,
            'penalty_details': penalty_details,
            'final_distance_to_goal': final_dist,
            'collision_count': collision_count,
        }

    def get_cache_stats(self):
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total * 100 if total > 0 else 0
        return {'hits': self._cache_hits, 'misses': self._cache_misses, 'hit_rate': hit_rate}


class INSGA_II:
    """改进的NSGA-II算法（修复版）"""

    def __init__(self, problem, opt_config=None):
        self.problem = problem
        self.config = opt_config or config
        self.n_segments = problem.n_segments
        self.population = []
        self.best_solutions = []

        # ε约束参数（动态调整）
        self.epsilon = self.config.epsilon_init if self.config.use_epsilon_constraint else 0.0

    def initialize_population(self):
        pop = []
        base = self.problem.base_heading
        print(f"初始化种群 (n={self.config.pop_size}, seg={self.n_segments})...")

        # === 策略1：精确直线航行（保证至少有基准解）===
        for _ in range(max(5, self.config.pop_size // 10)):
            ind = Individual(self.n_segments)
            ind.genes[:] = base  # 全部直线航行
            # 加微小扰动避免完全相同
            ind.genes += np.random.randn(self.n_segments) * 2
            ind.genes = ind.genes % 360
            self.problem.evaluate(ind)
            pop.append(ind)

        # === 策略2：渐进偏航（模拟合理绕行）===
        for _ in range(self.config.pop_size // 5):
            ind = Individual(self.n_segments)
            # 先偏离再回正
            phase = np.linspace(0, 2 * np.pi, self.n_segments)
            offset = np.random.uniform(10, 30) * np.sin(phase)
            ind.genes = (base + offset) % 360
            self.problem.evaluate(ind)
            pop.append(ind)

        # === 策略3：分段引导 ===
        for _ in range(self.config.pop_size // 5):
            ind = Individual(self.n_segments)
            # 前半程微调，后半程回正
            for i in range(self.n_segments):
                progress = i / self.n_segments
                max_offset = 20 * (1 - progress)  # 越接近终点偏航越小
                ind.genes[i] = (base + np.random.uniform(-max_offset, max_offset)) % 360
            self.problem.evaluate(ind)
            pop.append(ind)

        # === 策略4：随机探索（保持多样性）===
        while len(pop) < self.config.pop_size:
            ind = Individual(self.n_segments)
            # 限制随机范围
            max_offset = np.random.choice([15, 25, 40])  # 多种探索强度
            off = np.random.uniform(-max_offset, max_offset, self.n_segments)

            # 平滑处理：避免剧烈转向
            off = np.convolve(off, np.ones(3)/3, mode='same')

            cum = 0
            for i in range(self.n_segments):
                cum += off[i] * 0.3
                ind.genes[i] = (base + cum) % 360

            self.problem.evaluate(ind)
            pop.append(ind)

        # 统计
        feas = sum(1 for x in pop if x.constraint_violation < 1000)  # 放宽可行性判断
        collision_free = sum(1 for x in pop if x.route_info.get('collision_count', 0) == 0)
        print(f"初始种群: 低惩罚解 {feas}/{self.config.pop_size}, 无碰撞 {collision_free}")

        return pop

    def fast_nds(self, pop, epsilon: float = 0.0):
        fronts = [[]]
        for p in pop:
            p.domination_count = 0
            p.dominated_solutions = []
            for q in pop:
                if p.dominates(q, epsilon):
                    p.dominated_solutions.append(q)
                elif q.dominates(p, epsilon):
                    p.domination_count += 1
            if p.domination_count == 0:
                p.rank = 1
                fronts[0].append(p)

        i = 0
        while fronts[i]:
            nf = []
            for p in fronts[i]:
                for q in p.dominated_solutions:
                    q.domination_count -= 1
                    if q.domination_count == 0:
                        q.rank = i + 2
                        nf.append(q)
            i += 1
            fronts.append(nf)

        return fronts[:-1]

    def crowding_dist(self, front):
        """拥挤度计算（使用raw_objectives）"""
        if not front:
            return
        for x in front:
            x.crowding_distance = 0.0

        for m in range(2):
            front.sort(key=lambda x: x.raw_objectives[m])
            rng = front[-1].raw_objectives[m] - front[0].raw_objectives[m]
            if rng == 0:
                continue
            front[0].crowding_distance = front[-1].crowding_distance = float('inf')
            for i in range(1, len(front) - 1):
                front[i].crowding_distance += \
                    (front[i + 1].raw_objectives[m] - front[i - 1].raw_objectives[m]) / rng

    def select(self, pop):
        """锦标赛选择"""
        cands = np.random.choice(pop, min(3, len(pop)), replace=False)
        return min(cands, key=lambda x: (x.rank, -x.crowding_distance))

    def crossover(self, p1, p2):
        c1, c2 = Individual(self.n_segments), Individual(self.n_segments)

        # 混合交叉策略
        if np.random.rand() < 0.5:
            # BLX-α 交叉（原有）
            for i in range(self.n_segments):
                m = (p1.genes[i] + p2.genes[i]) / 2
                d = abs(p1.genes[i] - p2.genes[i])
                if d > 180:
                    d = 360 - d
                s = max(d / 3, 3)  # 减小扰动
                c1.genes[i] = (m + np.random.randn() * s) % 360
                c2.genes[i] = (m + np.random.randn() * s) % 360
        else:
            # 单点交叉 + 平滑
            cx_point = np.random.randint(1, self.n_segments)
            c1.genes[:cx_point] = p1.genes[:cx_point]
            c1.genes[cx_point:] = p2.genes[cx_point:]
            c2.genes[:cx_point] = p2.genes[:cx_point]
            c2.genes[cx_point:] = p1.genes[cx_point:]

            # 交叉点附近平滑处理
            if cx_point > 0 and cx_point < self.n_segments - 1:
                c1.genes[cx_point] = (c1.genes[cx_point-1] + c1.genes[cx_point+1]) / 2
                c2.genes[cx_point] = (c2.genes[cx_point-1] + c2.genes[cx_point+1]) / 2

        return c1, c2

    def mutate(self, ind):
        for i in range(self.n_segments):
            if np.random.rand() < self.config.pm:
                # 自适应变异幅度
                if i == 0 or i == self.n_segments - 1:
                    # 首尾段小变异
                    delta = np.random.randn() * 10
                else:
                    # 中间段可稍大
                    delta = np.random.randn() * 15

                ind.genes[i] = (ind.genes[i] + delta) % 360

        # 平滑处理：限制相邻航向差
        for i in range(1, self.n_segments):
            diff = ind.genes[i] - ind.genes[i-1]
            if diff > 180:
                diff -= 360
            elif diff < -180:
                diff += 360

            if abs(diff) > config.max_turn_angle:
                # 限制转向角
                ind.genes[i] = (ind.genes[i-1] + np.sign(diff) * config.max_turn_angle) % 360

    def evolve(self):
        self.population = self.initialize_population()

        history = {
            'best_cost': [],        # 最优可行解成本
            'best_time': [],        # 最优可行解时间
            'best_raw_cost': [],    # 新增：不含惩罚的真实成本
            'best_raw_time': [],    # 新增：不含惩罚的真实时间
            'pareto_fronts': [],
            'feasible_count': [],
            'collision_free_count': [],
            'epsilon_values': [],   # 新增：ε值变化
            'front_size': [],       # 新增：前沿规模
        }

        for gen in range(self.config.max_gen):
            # 动态调整ε（线性衰减）
            if self.config.use_epsilon_constraint:
                progress = gen / self.config.max_gen
                self.epsilon = self.config.epsilon_init * (1 - progress) + \
                               self.config.epsilon_final * progress

            # 非支配排序
            fronts = self.fast_nds(self.population, self.epsilon)
            for f in fronts:
                self.crowding_dist(f)

            # 生成子代
            offspring = []
            while len(offspring) < self.config.pop_size:
                p1, p2 = self.select(self.population), self.select(self.population)
                if np.random.rand() < self.config.pc:
                    c1, c2 = self.crossover(p1, p2)
                else:
                    c1, c2 = copy.deepcopy(p1), copy.deepcopy(p2)
                self.mutate(c1)
                self.mutate(c2)
                self.problem.evaluate(c1)
                self.problem.evaluate(c2)
                offspring.extend([c1, c2])

            # 合并与选择
            combined = self.population + offspring[:self.config.pop_size]
            fronts = self.fast_nds(combined, self.epsilon)

            new_pop = []
            for f in fronts:
                if len(new_pop) + len(f) <= self.config.pop_size:
                    new_pop.extend(f)
                else:
                    self.crowding_dist(f)
                    f.sort(key=lambda x: x.crowding_distance, reverse=True)
                    new_pop.extend(f[:self.config.pop_size - len(new_pop)])
                    break
            self.population = new_pop

            # === 修复：正确的统计方式 ===
            # 找出所有可行解（低惩罚）
            feas = [x for x in fronts[0] if x.constraint_violation < 1000]
            collision_free = [x for x in feas if x.route_info.get('collision_count', 0) == 0]

            # 统计
            fc = len(feas)
            cfc = len(collision_free)
            front_size = len(fronts[0])

            # 记录最优值（使用raw_objectives，不含惩罚）
            if feas:
                bc_raw = min(x.raw_objectives[0] for x in feas)
                bt_raw = min(x.raw_objectives[1] for x in feas)
                bc = min(x.objectives[0] for x in feas)
                bt = min(x.objectives[1] for x in feas)
            else:
                # 无可行解时，找惩罚最小的
                best_ind = min(fronts[0], key=lambda x: x.constraint_violation)
                bc_raw = best_ind.raw_objectives[0]
                bt_raw = best_ind.raw_objectives[1]
                bc = best_ind.objectives[0]
                bt = best_ind.objectives[1]

            history['best_cost'].append(bc)
            history['best_time'].append(bt)
            history['best_raw_cost'].append(bc_raw)
            history['best_raw_time'].append(bt_raw)
            history['pareto_fronts'].append(copy.deepcopy(fronts[0]))
            history['feasible_count'].append(fc)
            history['collision_free_count'].append(cfc)
            history['epsilon_values'].append(self.epsilon)
            history['front_size'].append(front_size)

            if (gen + 1) % 20 == 0:
                print(f"Gen {gen + 1}/{self.config.max_gen} | "
                      f"Front:{front_size} | Feas:{fc} | NoCol:{cfc} | "
                      f"Cost:{bc_raw:.0f} | Time:{bt_raw:.1f}h | ε:{self.epsilon:.0f}")

        # 最终处理
        fronts = self.fast_nds(self.population, 0)  # 最终使用严格标准
        self.best_solutions = [x for x in fronts[0] if x.constraint_violation < 1000]

        if not self.best_solutions:
            # 如果没有完全可行解，返回惩罚最小的
            self.best_solutions = sorted(fronts[0], key=lambda x: x.constraint_violation)[:10]
            print("⚠ 警告: 未找到完全可行解，返回惩罚最小的解")

        collision_free_final = [x for x in self.best_solutions
                                if x.route_info.get('collision_count', 0) == 0]
        print(f"\n最终Pareto前沿: {len(self.best_solutions)} 解, "
              f"其中无碰撞: {len(collision_free_final)} 解")

        if config.enable_cache:
            stats = self.problem.get_cache_stats()
            print(f"缓存命中率: {stats['hit_rate']:.1f}%")

        return history


# ==================== 结果绘制类（修复版）====================
class ResultPlotter:
    """结果分图绘制器（修复版）"""

    def __init__(self, optimizer, history, grid_processor=None):
        self.optimizer = optimizer
        self.history = history
        self.grid_processor = grid_processor

        # 使用raw_objectives筛选合理解
        self.reasonable = [x for x in optimizer.best_solutions
                           if x.raw_objectives[0] < 1e7 and x.raw_objectives[1] < 500]

        if not self.reasonable:
            self.reasonable = optimizer.best_solutions[:10]

    def plot_pareto_front(self, save_path: str = None, figsize=(10, 8)):
        fig, ax = plt.subplots(figsize=figsize)

        if self.reasonable:
            # 使用不含惩罚的真实目标值
            costs = [x.raw_objectives[0] for x in self.reasonable]
            times = [x.raw_objectives[1] for x in self.reasonable]

            # 区分有无碰撞
            colors = ['green' if x.route_info.get('collision_count', 0) == 0
                      else 'orange' for x in self.reasonable]

            ax.scatter(costs, times, s=100, alpha=0.7, c=colors,
                       edgecolors='black')

            # 标注极值解
            if len(self.reasonable) > 1:
                best_cost = min(self.reasonable, key=lambda x: x.raw_objectives[0])
                best_time = min(self.reasonable, key=lambda x: x.raw_objectives[1])

                ax.scatter([best_cost.raw_objectives[0]], [best_cost.raw_objectives[1]],
                           s=300, c='blue', marker='*', zorder=5,
                           label=f'最低成本: ${best_cost.raw_objectives[0]:,.0f}')
                ax.scatter([best_time.raw_objectives[0]], [best_time.raw_objectives[1]],
                           s=300, c='red', marker='*', zorder=5,
                           label=f'最短时间: {best_time.raw_objectives[1]:.1f}h')

            ax.scatter([], [], c='green', s=80, label='无碰撞解')
            ax.scatter([], [], c='orange', s=80, label='有碰撞解')

        ax.set_xlabel('运营成本 (USD)', fontsize=12)
        ax.set_ylabel('航行时间 (小时)', fontsize=12)
        ax.set_title(f'Pareto最优前沿 (共{len(self.reasonable)}个解)',
                     fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Pareto前沿图已保存: {save_path}")
        plt.show()

    def plot_convergence(self, save_path: str = None, figsize=(16, 10)):
        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # 成本收敛（使用raw值）
        if 'best_raw_cost' in self.history:
            axes[0, 0].plot(self.history['best_raw_cost'], 'b-', linewidth=2, label='真实成本')
        axes[0, 0].plot(self.history['best_cost'], 'b--', linewidth=1, alpha=0.5, label='含惩罚')
        axes[0, 0].set_xlabel('迭代代数', fontsize=11)
        axes[0, 0].set_ylabel('最优成本 (USD)', fontsize=11)
        axes[0, 0].set_title('成本收敛', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 时间收敛
        if 'best_raw_time' in self.history:
            axes[0, 1].plot(self.history['best_raw_time'], 'r-', linewidth=2, label='真实时间')
        axes[0, 1].plot(self.history['best_time'], 'r--', linewidth=1, alpha=0.5, label='含惩罚')
        axes[0, 1].set_xlabel('迭代代数', fontsize=11)
        axes[0, 1].set_ylabel('最优时间 (小时)', fontsize=11)
        axes[0, 1].set_title('时间收敛', fontsize=12, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 可行解演化
        axes[1, 0].plot(self.history['feasible_count'], 'g-', linewidth=2, label='可行解')
        if 'collision_free_count' in self.history:
            axes[1, 0].plot(self.history['collision_free_count'], 'b-',
                            linewidth=2, label='无碰撞解')
        axes[1, 0].set_xlabel('迭代代数', fontsize=11)
        axes[1, 0].set_ylabel('解数量', fontsize=11)
        axes[1, 0].set_title('可行解演化', fontsize=12, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 前沿规模 + ε值
        if 'front_size' in self.history:
            ax1 = axes[1, 1]
            ax1.plot(self.history['front_size'], 'purple', linewidth=2, label='前沿规模')
            ax1.set_xlabel('迭代代数', fontsize=11)
            ax1.set_ylabel('前沿规模', fontsize=11, color='purple')
            ax1.tick_params(axis='y', labelcolor='purple')

            if 'epsilon_values' in self.history:
                ax2 = ax1.twinx()
                ax2.plot(self.history['epsilon_values'], 'orange', linewidth=2,
                         linestyle='--', label='ε值')
                ax2.set_ylabel('ε值', fontsize=11, color='orange')
                ax2.tick_params(axis='y', labelcolor='orange')

            ax1.set_title('前沿规模与ε约束', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, '无额外数据', ha='center', va='center',
                            transform=axes[1, 1].transAxes)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 收敛曲线图已保存: {save_path}")
        plt.show()

    def plot_route_on_grid(self, route_idx: int = 0, save_path: str = None,
                           figsize=(12, 14), show_land_only: bool = True):
        """在栅格上绘制航线"""
        if not self.reasonable:
            print("无合理解")
            return

        if self.grid_processor is None:
            print("无栅格数据")
            return

        sol = self.reasonable[min(route_idx, len(self.reasonable) - 1)]
        positions = sol.route_info['positions']
        collision_count = sol.route_info.get('collision_count', 0)

        title = (f"优化航线 (成本=${sol.raw_objectives[0]:,.0f}, "
                 f"时间={sol.raw_objectives[1]:.1f}h)\n"
                 f"碰撞段: {collision_count}")

        self.grid_processor.plot_grid(
            route_positions=positions,
            title=title,
            save_path=save_path,
            figsize=figsize,
            show_land_only=show_land_only,
            show_collision_check=True
        )

    def plot_multiple_routes_on_grid(self, n_routes: int = 5, save_path: str = None,
                                     figsize=(12, 14), show_land_only: bool = True):
        """在栅格上绘制多条航线对比"""
        if not self.reasonable:
            print("无合理解")
            return

        if self.grid_processor is None:
            print("无栅格数据，使用简化绘图")
            self._plot_routes_simple(n_routes, save_path, figsize)
            return

        fig, ax = plt.subplots(figsize=figsize)

        if show_land_only and self.grid_processor.land_only_map is not None:
            display_map = self.grid_processor.land_only_map
            map_label = "仅陆地障碍"
        else:
            display_map = self.grid_processor.grid_map
            map_label = "完整障碍"

        ax.imshow(display_map, cmap='gray_r', origin='upper', aspect='equal')

        colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan']
        for i, sol in enumerate(self.reasonable[:n_routes]):
            positions = sol.route_info['positions']
            collision_count = sol.route_info.get('collision_count', 0)

            grid_coords = []
            for lon, lat in positions:
                row, col = self.grid_processor.lonlat_to_grid(lon, lat)
                if row is not None:
                    grid_coords.append((col, row))

            if grid_coords:
                coords = np.array(grid_coords)
                c = colors[i % len(colors)]
                collision_mark = " ⚠" if collision_count > 0 else ""
                ax.plot(coords[:, 0], coords[:, 1], '-', color=c, linewidth=2,
                        label=f'方案{i + 1}: ${sol.raw_objectives[0]:,.0f}, '
                              f'{sol.raw_objectives[1]:.0f}h{collision_mark}')

        for name, (lon, lat) in self.grid_processor.key_ports.items():
            row, col = self.grid_processor.lonlat_to_grid(lon, lat)
            if row is not None:
                ax.plot(col, row, 'c*', markersize=20, zorder=10)
                ax.text(col + 15, row, name, fontsize=10, color='blue')

        ax.set_title(f'Pareto最优航线对比 [{map_label}]', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 多航线对比图已保存: {save_path}")
        plt.show()

    def _plot_routes_simple(self, n_routes, save_path, figsize):
        """简化的航线绘图（无栅格）"""
        fig, ax = plt.subplots(figsize=figsize)

        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i, sol in enumerate(self.reasonable[:n_routes]):
            pos = np.array(sol.route_info['positions'])
            ax.plot(pos[:, 0], pos[:, 1], '-o', color=colors[i % len(colors)],
                    markersize=3, linewidth=2,
                    label=f'方案{i + 1}: ${sol.raw_objectives[0]:,.0f}, '
                          f'{sol.raw_objectives[1]:.0f}h')

        ax.plot(121.5, 31.2, 'g*', markersize=20, label='上海')
        ax.plot(103.85, 1.27, 'm*', markersize=20, label='新加坡')

        ax.set_xlabel('经度 (°E)', fontsize=12)
        ax.set_ylabel('纬度 (°N)', fontsize=12)
        ax.set_title('Pareto最优航线对比', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_best_solution_info(self, save_path: str = None, figsize=(10, 8)):
        """绘制最优解信息"""
        if not self.reasonable:
            print("无合理解")
            return

        best = min(self.reasonable, key=lambda x: x.raw_objectives[0])
        collision_count = best.route_info.get('collision_count', 0)

        fig, ax = plt.subplots(figsize=figsize)
        ax.axis('off')

        info = f"""
        ══════════════════════════════════════════
                    最优航线方案详情
        ══════════════════════════════════════════

        【成本信息】
          真实运营成本:   ${best.raw_objectives[0]:>15,.0f}
          含惩罚成本:     ${best.objectives[0]:>15,.0f}
          燃油成本:       ${best.route_info['total_cost']:>15,.0f}

        【时间信息】
          总航行时间:     {best.raw_objectives[1]:>15.1f} 小时
                         ({best.raw_objectives[1] / 24:>15.1f} 天)

        【航程信息】
          总航程:         {best.route_info['total_distance']:>15.0f} 海里
          距终点:         {best.route_info['final_distance_to_goal']:>15.0f} 海里

        【燃油信息】
          燃油消耗:       {best.route_info['fuel_consumption']:>15.0f} kg
                         ({best.route_info['fuel_consumption'] / 1000:>15.1f} 吨)

        【航速信息】
          航段数:         {len(best.route_info['speeds']):>15}
          平均航速:       {np.mean(best.route_info['speeds']):>15.1f} 节
          最大航速:       {np.max(best.route_info['speeds']):>15.1f} 节
          最小航速:       {np.min(best.route_info['speeds']):>15.1f} 节

        【约束检测】
          惩罚值:         {best.constraint_violation:>15.0f}
          碰撞段数:       {collision_count:>15}
          状态:           {'✓ 可行' if best.constraint_violation < 1000 else '⚠ 有约束违反':>15}

        【Pareto前沿】
          总解数:         {len(self.reasonable):>15}

        ══════════════════════════════════════════
        """

        ax.text(0.05, 0.95, info, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_title('最优解详细信息', fontsize=14, fontweight='bold')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 最优解信息图已保存: {save_path}")
        plt.show()

    def plot_all_separate(self, save_prefix: str = "result", show_land_only: bool = True):
        """分别绘制所有图表"""
        print("\n正在生成各图表...")

        self.plot_pareto_front(f"{save_prefix}_01_pareto_front.png")
        self.plot_convergence(f"{save_prefix}_02_convergence.png")
        self.plot_best_solution_info(f"{save_prefix}_03_best_solution_info.png")

        if self.grid_processor:
            self.plot_route_on_grid(0, f"{save_prefix}_04_best_route.png",
                                    show_land_only=show_land_only)
            self.plot_multiple_routes_on_grid(5, f"{save_prefix}_05_multi_routes.png",
                                              show_land_only=show_land_only)
        else:
            self._plot_routes_simple(5, f"{save_prefix}_04_routes.png", (12, 10))

        print("\n✓ 所有图表生成完成！")


if __name__ == "__main__":
    print("INSGA-II v6 (修复版) 已加载")
    print("修复内容:")
    print("  1. 分离raw_objectives与惩罚")
    print("  2. 使用CDP约束支配原则")
    print("  3. 改进初始化和变异策略")
    print("  4. 增加ε约束动态调整")