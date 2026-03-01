import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import copy
from scipy.spatial.distance import cdist

# 导入所有需要的类
from insga2_core import INSGA_II, Individual, RouteProblem, OptimizationConfig, config

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ==================== 共享工具函数 ====================

def cdp_dominates(p: Individual, q: Individual) -> bool:
    """
    约束支配原则 (Constraint Domination Principle, CDP)

    规则1: 可行解支配不可行解
    规则2: 两个不可行解，约束违反度小的更优
    规则3: 两个可行解，按Pareto支配判断（使用raw_objectives）

    可行性阈值: constraint_violation < 1000
    """
    FEASIBILITY_THRESHOLD = 1000.0

    p_feasible = p.constraint_violation < FEASIBILITY_THRESHOLD
    q_feasible = q.constraint_violation < FEASIBILITY_THRESHOLD

    # 规则1
    if p_feasible and not q_feasible:
        return True
    if not p_feasible and q_feasible:
        return False

    # 规则2
    if not p_feasible and not q_feasible:
        return p.constraint_violation < q.constraint_violation

    # 规则3: 都可行，用 raw_objectives 做 Pareto 支配判断
    better = False
    for i in range(len(p.raw_objectives)):
        if p.raw_objectives[i] > q.raw_objectives[i]:
            return False
        elif p.raw_objectives[i] < q.raw_objectives[i]:
            better = True
    return better


def smart_initialize(problem, pop_size, n_segments) -> List[Individual]:
    """
    共享的智能初始化策略（与INSGA-II保持一致）

    策略1: 精确直线航行（保证基准解）
    策略2: 渐进偏航（模拟合理绕行）
    策略3: 分段引导（前半程微调，后半程回正）
    策略4: 随机探索（保持多样性）
    """
    pop = []
    base = problem.base_heading

    # === 策略1: 精确直线航行 ===
    for _ in range(max(5, pop_size // 10)):
        ind = Individual(n_segments)
        ind.genes[:] = base
        ind.genes += np.random.randn(n_segments) * 2
        ind.genes = ind.genes % 360
        problem.evaluate(ind)
        pop.append(ind)

    # === 策略2: 渐进偏航 ===
    for _ in range(pop_size // 5):
        ind = Individual(n_segments)
        phase = np.linspace(0, 2 * np.pi, n_segments)
        offset = np.random.uniform(10, 30) * np.sin(phase)
        ind.genes = (base + offset) % 360
        problem.evaluate(ind)
        pop.append(ind)

    # === 策略3: 分段引导 ===
    for _ in range(pop_size // 5):
        ind = Individual(n_segments)
        for i in range(n_segments):
            progress = i / n_segments
            max_offset = 20 * (1 - progress)
            ind.genes[i] = (base + np.random.uniform(-max_offset, max_offset)) % 360
        problem.evaluate(ind)
        pop.append(ind)

    # === 策略4: 随机探索 ===
    while len(pop) < pop_size:
        ind = Individual(n_segments)
        max_offset = np.random.choice([15, 25, 40])
        off = np.random.uniform(-max_offset, max_offset, n_segments)
        off = np.convolve(off, np.ones(3) / 3, mode='same')

        cum = 0
        for i in range(n_segments):
            cum += off[i] * 0.3
            ind.genes[i] = (base + cum) % 360

        problem.evaluate(ind)
        pop.append(ind)

    # 统计
    feas = sum(1 for x in pop if x.constraint_violation < 1000)
    collision_free = sum(1 for x in pop if x.route_info.get('collision_count', 0) == 0)
    print(f"  智能初始化: 低惩罚解 {feas}/{pop_size}, 无碰撞 {collision_free}")

    return pop[:pop_size]


def extract_pareto_front_cdp(population: List[Individual]) -> List[Individual]:
    """使用CDP从种群中提取非支配解"""
    pf = []
    for p in population:
        dominated = False
        for q in population:
            if q is not p and cdp_dominates(q, p):
                dominated = True
                break
        if not dominated:
            pf.append(p)
    return pf


def crowding_distance_raw(front: List[Individual]):
    """基于raw_objectives计算拥挤度距离"""
    if not front:
        return
    n_obj = 2
    for ind in front:
        ind.crowding_distance = 0.0

    for m in range(n_obj):
        front.sort(key=lambda x: x.raw_objectives[m])
        obj_range = front[-1].raw_objectives[m] - front[0].raw_objectives[m]
        if obj_range == 0:
            continue
        front[0].crowding_distance = float('inf')
        front[-1].crowding_distance = float('inf')
        for i in range(1, len(front) - 1):
            front[i].crowding_distance += (
                    (front[i + 1].raw_objectives[m] - front[i - 1].raw_objectives[m]) / obj_range
            )


def record_history(history: dict, fronts: list, population: list):
    """统一的历史记录方法（使用raw_objectives）"""
    FEASIBILITY_THRESHOLD = 1000.0

    # 从第一前沿中找可行解
    feas = [x for x in fronts[0] if x.constraint_violation < FEASIBILITY_THRESHOLD]

    if feas:
        best_cost = min(x.raw_objectives[0] for x in feas)
        best_time = min(x.raw_objectives[1] for x in feas)
    elif fronts[0]:
        # 无可行解，用惩罚最小的
        best_ind = min(fronts[0], key=lambda x: x.constraint_violation)
        best_cost = best_ind.raw_objectives[0]
        best_time = best_ind.raw_objectives[1]
    else:
        best_cost = float('inf')
        best_time = float('inf')

    history['best_cost'].append(best_cost)
    history['best_time'].append(best_time)
    history['pareto_fronts'].append(copy.deepcopy(fronts[0] if fronts[0] else []))

    return best_cost, best_time


def smooth_mutation(ind: Individual, n_segments: int, pm: float, max_turn_angle: float = 45.0):
    """带平滑处理的变异操作（共享）"""
    for i in range(n_segments):
        if np.random.rand() < pm:
            if i == 0 or i == n_segments - 1:
                delta = np.random.randn() * 10
            else:
                delta = np.random.randn() * 15
            ind.genes[i] = (ind.genes[i] + delta) % 360

    # 平滑处理：限制相邻航向差
    for i in range(1, n_segments):
        diff = ind.genes[i] - ind.genes[i - 1]
        if diff > 180:
            diff -= 360
        elif diff < -180:
            diff += 360
        if abs(diff) > max_turn_angle:
            ind.genes[i] = (ind.genes[i - 1] + np.sign(diff) * max_turn_angle) % 360


# ==================== 标准NSGA-II（CDP修复版）====================
class StandardNSGAII:
    """标准NSGA-II算法（CDP修复版 - 使用raw_objectives + 约束支配原则）"""

    def __init__(self, problem, opt_config=None):
        self.problem = problem
        self.config = opt_config if opt_config else config
        self.population = []
        self.best_solutions = []

    def initialize_population(self):
        """使用共享智能初始化"""
        print("  [标准NSGA-II] 智能初始化...")
        return smart_initialize(self.problem, self.config.pop_size, self.config.n_segments)

    def fast_non_dominated_sort(self, population):
        """快速非支配排序（基于CDP）"""
        fronts = [[]]
        for p in population:
            p.domination_count = 0
            p.dominated_solutions = []
            for q in population:
                if p is q:
                    continue
                if cdp_dominates(p, q):
                    p.dominated_solutions.append(q)
                elif cdp_dominates(q, p):
                    p.domination_count += 1
            if p.domination_count == 0:
                p.rank = 1
                fronts[0].append(p)

        i = 0
        while fronts[i]:
            next_front = []
            for p in fronts[i]:
                for q in p.dominated_solutions:
                    q.domination_count -= 1
                    if q.domination_count == 0:
                        q.rank = i + 2
                        next_front.append(q)
            i += 1
            fronts.append(next_front)

        return fronts[:-1]

    def crowding_distance_assignment(self, front):
        """拥挤度距离计算（基于raw_objectives）"""
        crowding_distance_raw(front)

    def tournament_selection(self, population):
        """锦标赛选择"""
        tournament_size = 2
        selected = np.random.choice(population, tournament_size, replace=False)
        selected = sorted(selected, key=lambda x: (x.rank, -x.crowding_distance))
        return selected[0]

    def sbx_crossover(self, parent1, parent2, eta=15):
        """标准SBX交叉"""
        child1 = Individual(self.config.n_segments)
        child2 = Individual(self.config.n_segments)

        for i in range(self.config.n_segments):
            if np.random.rand() <= 0.5:
                u = np.random.rand()
                if u <= 0.5:
                    beta = (2 * u) ** (1 / (eta + 1))
                else:
                    beta = (1 / (2 * (1 - u))) ** (1 / (eta + 1))

                child1.genes[i] = 0.5 * ((1 + beta) * parent1.genes[i] +
                                         (1 - beta) * parent2.genes[i])
                child2.genes[i] = 0.5 * ((1 - beta) * parent1.genes[i] +
                                         (1 + beta) * parent2.genes[i])
                child1.genes[i] = child1.genes[i] % 360
                child2.genes[i] = child2.genes[i] % 360
            else:
                child1.genes[i] = parent1.genes[i]
                child2.genes[i] = parent2.genes[i]

        return child1, child2

    def polynomial_mutation(self, individual):
        """带平滑的多项式变异"""
        smooth_mutation(individual, self.config.n_segments, self.config.pm)

    def standard_elitism(self, fronts):
        """标准精英保留策略"""
        next_population = []
        for front in fronts:
            if len(next_population) + len(front) <= self.config.pop_size:
                next_population.extend(front)
            else:
                self.crowding_distance_assignment(front)
                front.sort(key=lambda x: x.crowding_distance, reverse=True)
                n_needed = self.config.pop_size - len(next_population)
                next_population.extend(front[:n_needed])
                break
        return next_population

    def evolve(self):
        """标准NSGA-II主循环（CDP版）"""
        self.population = self.initialize_population()

        history = {
            'best_cost': [],
            'best_time': [],
            'pareto_fronts': [],
        }

        for gen in range(self.config.max_gen):
            fronts = self.fast_non_dominated_sort(self.population)
            for front in fronts:
                self.crowding_distance_assignment(front)

            offspring = []
            while len(offspring) < self.config.pop_size:
                parent1 = self.tournament_selection(self.population)
                parent2 = self.tournament_selection(self.population)

                if np.random.rand() < self.config.pc:
                    child1, child2 = self.sbx_crossover(parent1, parent2)
                else:
                    child1 = copy.deepcopy(parent1)
                    child2 = copy.deepcopy(parent2)

                self.polynomial_mutation(child1)
                self.polynomial_mutation(child2)
                self.problem.evaluate(child1)
                self.problem.evaluate(child2)
                offspring.extend([child1, child2])

            combined = self.population + offspring[:self.config.pop_size]
            fronts = self.fast_non_dominated_sort(combined)
            self.population = self.standard_elitism(fronts)

            # 记录历史（使用raw_objectives）
            fronts_for_record = self.fast_non_dominated_sort(self.population)
            best_cost, best_time = record_history(history, fronts_for_record, self.population)

            if (gen + 1) % 20 == 0:
                feas = sum(1 for x in fronts_for_record[0] if x.constraint_violation < 1000)
                print(f"[标准NSGA-II] Gen {gen + 1}/{self.config.max_gen} - "
                      f"Front: {len(fronts_for_record[0])} | Feas: {feas} | "
                      f"Cost: {best_cost:.0f} | Time: {best_time:.1f}h")

        fronts = self.fast_non_dominated_sort(self.population)
        # 优先返回可行解
        feasible = [x for x in fronts[0] if x.constraint_violation < 1000]
        if feasible:
            self.best_solutions = feasible
        else:
            self.best_solutions = sorted(fronts[0], key=lambda x: x.constraint_violation)[:10]
            print("  ⚠ [标准NSGA-II] 未找到完全可行解")

        print(f"[标准NSGA-II] 完成, Pareto前沿: {len(self.best_solutions)}")
        return history


# ==================== MOEA/D算法（CDP修复版）====================
class MOEAD:
    """
    MOEA/D - 基于分解的多目标进化算法（CDP修复版）
    """

    def __init__(self, problem, opt_config=None):
        self.problem = problem
        self.config = opt_config if opt_config else config
        self.population = []
        self.best_solutions = []

        self.n_neighbors = 20
        self.delta = 0.9
        self.n_replace = 2
        self.decomposition = 'tchebycheff'

        self.weights = None
        self.neighbors = None
        self.z_ideal = None

    def _generate_weight_vectors(self, n_weights):
        weights = []
        for i in range(n_weights):
            w1 = i / max(n_weights - 1, 1)
            w2 = 1.0 - w1
            weights.append([w1, w2])
        return np.array(weights)

    def _compute_neighbors(self):
        n = len(self.weights)
        distances = cdist(self.weights, self.weights, 'euclidean')
        self.neighbors = np.zeros((n, self.n_neighbors), dtype=int)
        for i in range(n):
            self.neighbors[i] = np.argsort(distances[i])[:self.n_neighbors]

    def _tchebycheff(self, ind, weight):
        """切比雪夫分解函数 - 使用raw_objectives"""
        objs = np.array(ind.raw_objectives)
        # 对不可行解施加额外惩罚
        penalty = max(0, ind.constraint_violation - 1000) * 0.01
        return np.max(weight * np.abs(objs - self.z_ideal)) + penalty

    def _get_subproblem_value(self, ind, weight):
        return self._tchebycheff(ind, weight)

    def _update_ideal_point(self, ind):
        """更新理想点 - 只用可行解更新，或者用raw_objectives"""
        for j in range(2):
            if ind.raw_objectives[j] < self.z_ideal[j]:
                # 只有约束违反度较小时才更新理想点
                if ind.constraint_violation < 5000:
                    self.z_ideal[j] = ind.raw_objectives[j]

    def initialize_population(self):
        """使用共享智能初始化"""
        print("  [MOEA/D] 智能初始化...")
        return smart_initialize(self.problem, self.config.pop_size, self.config.n_segments)

    def _differential_evolution_operator(self, ind, parent1, parent2):
        """差分进化算子 + 平滑变异"""
        child = Individual(self.config.n_segments)
        F = 0.5
        CR = 0.9
        j_rand = np.random.randint(0, self.config.n_segments)

        for j in range(self.config.n_segments):
            if np.random.rand() < CR or j == j_rand:
                child.genes[j] = (ind.genes[j] +
                                  F * (parent1.genes[j] - parent2.genes[j])) % 360
            else:
                child.genes[j] = ind.genes[j]

        # 使用共享的平滑变异
        smooth_mutation(child, self.config.n_segments, self.config.pm)
        return child

    def evolve(self):
        """MOEA/D主循环（CDP版）"""
        print(f"[MOEA/D] 初始化 (种群={self.config.pop_size}, "
              f"邻域={self.n_neighbors}, 分解={self.decomposition})")

        self.weights = self._generate_weight_vectors(self.config.pop_size)
        self.n_neighbors = min(self.n_neighbors, self.config.pop_size)
        self._compute_neighbors()

        self.population = self.initialize_population()

        # 初始化理想点 - 使用raw_objectives
        self.z_ideal = np.array([
            min(ind.raw_objectives[0] for ind in self.population),
            min(ind.raw_objectives[1] for ind in self.population)
        ])

        history = {
            'best_cost': [],
            'best_time': [],
            'pareto_fronts': [],
        }

        for gen in range(self.config.max_gen):
            for i in range(self.config.pop_size):
                if np.random.rand() < self.delta:
                    mating_pool = self.neighbors[i]
                else:
                    mating_pool = np.arange(self.config.pop_size)

                parents_idx = np.random.choice(mating_pool, 2, replace=False)
                parent1 = self.population[parents_idx[0]]
                parent2 = self.population[parents_idx[1]]

                child = self._differential_evolution_operator(
                    self.population[i], parent1, parent2)
                self.problem.evaluate(child)

                self._update_ideal_point(child)

                replace_count = 0
                perm = np.random.permutation(len(mating_pool))
                for idx in perm:
                    j = mating_pool[idx]
                    child_val = self._get_subproblem_value(child, self.weights[j])
                    current_val = self._get_subproblem_value(
                        self.population[j], self.weights[j])

                    if child_val < current_val:
                        self.population[j] = copy.deepcopy(child)
                        replace_count += 1

                    if replace_count >= self.n_replace:
                        break

            # 提取当前非支配前沿（CDP）
            pf = extract_pareto_front_cdp(self.population)

            # 记录历史
            feas = [x for x in pf if x.constraint_violation < 1000]
            if feas:
                best_cost = min(x.raw_objectives[0] for x in feas)
                best_time = min(x.raw_objectives[1] for x in feas)
            elif pf:
                best_ind = min(pf, key=lambda x: x.constraint_violation)
                best_cost = best_ind.raw_objectives[0]
                best_time = best_ind.raw_objectives[1]
            else:
                best_cost = float('inf')
                best_time = float('inf')

            history['best_cost'].append(best_cost)
            history['best_time'].append(best_time)
            history['pareto_fronts'].append(copy.deepcopy(pf))

            if (gen + 1) % 20 == 0:
                n_feas = len(feas) if feas else 0
                print(f"[MOEA/D] Gen {gen + 1}/{self.config.max_gen} - "
                      f"PF: {len(pf)} | Feas: {n_feas} | "
                      f"Cost: {best_cost:.0f} | Time: {best_time:.1f}h")

        self.best_solutions = extract_pareto_front_cdp(self.population)
        # 优先可行解
        feasible = [x for x in self.best_solutions if x.constraint_violation < 1000]
        if feasible:
            self.best_solutions = feasible
        else:
            self.best_solutions = sorted(self.best_solutions,
                                         key=lambda x: x.constraint_violation)[:10]

        print(f"[MOEA/D] 完成, Pareto前沿: {len(self.best_solutions)}")
        return history


# ==================== SPEA2算法（CDP修复版）====================
class SPEA2:
    """
    SPEA2 - 改进的强度Pareto进化算法（CDP修复版）
    """

    def __init__(self, problem, opt_config=None):
        self.problem = problem
        self.config = opt_config if opt_config else config
        self.population = []
        self.archive = []
        self.archive_size = self.config.pop_size
        self.best_solutions = []

    def initialize_population(self):
        """使用共享智能初始化"""
        print("  [SPEA2] 智能初始化...")
        return smart_initialize(self.problem, self.config.pop_size, self.config.n_segments)

    def _compute_fitness(self, combined):
        """
        计算SPEA2适应度值（CDP版）

        改进：对不可行解增加额外的强度惩罚
        """
        n = len(combined)
        FEASIBILITY_THRESHOLD = 1000.0

        # 1. 强度值（使用CDP支配）
        strength = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if i != j and cdp_dominates(combined[i], combined[j]):
                    strength[i] += 1

        # 2. 原始适应度
        raw_fitness = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if i != j and cdp_dominates(combined[j], combined[i]):
                    raw_fitness[i] += strength[j]

        # 3. 密度估计（基于raw_objectives）
        if n <= 1:
            for i, ind in enumerate(combined):
                ind.crowding_distance = -(raw_fitness[i])
            return raw_fitness

        objs = np.array([ind.raw_objectives for ind in combined])
        obj_min = objs.min(axis=0)
        obj_max = objs.max(axis=0)
        obj_range = obj_max - obj_min
        obj_range[obj_range == 0] = 1.0
        objs_norm = (objs - obj_min) / obj_range

        dist_matrix = cdist(objs_norm, objs_norm, 'euclidean')
        k = int(np.sqrt(n))
        k = max(k, 1)

        density = np.zeros(n)
        for i in range(n):
            sorted_dists = np.sort(dist_matrix[i])
            sigma_k = sorted_dists[min(k, n - 1)]
            density[i] = 1.0 / (sigma_k + 2.0)

        # 4. 最终适应度
        fitness = raw_fitness + density

        for i, ind in enumerate(combined):
            ind.crowding_distance = -fitness[i]
            ind.rank = int(raw_fitness[i])

        return fitness

    def _environmental_selection(self, combined, fitness):
        """SPEA2环境选择"""
        n = len(combined)

        non_dominated_idx = [i for i in range(n) if fitness[i] < 1.0]
        dominated_idx = [i for i in range(n) if fitness[i] >= 1.0]

        if len(non_dominated_idx) == self.archive_size:
            return [copy.deepcopy(combined[i]) for i in non_dominated_idx]

        elif len(non_dominated_idx) < self.archive_size:
            archive = [copy.deepcopy(combined[i]) for i in non_dominated_idx]
            dominated_sorted = sorted(dominated_idx, key=lambda i: fitness[i])
            for i in dominated_sorted:
                if len(archive) >= self.archive_size:
                    break
                archive.append(copy.deepcopy(combined[i]))
            return archive

        else:
            remaining = list(non_dominated_idx)
            while len(remaining) > self.archive_size:
                current_objs = np.array([combined[i].raw_objectives for i in remaining])
                c_min = current_objs.min(axis=0)
                c_max = current_objs.max(axis=0)
                c_range = c_max - c_min
                c_range[c_range == 0] = 1.0
                c_norm = (current_objs - c_min) / c_range

                dist_mat = cdist(c_norm, c_norm, 'euclidean')
                np.fill_diagonal(dist_mat, np.inf)

                min_dists = np.min(dist_mat, axis=1)
                remove_idx = np.argmin(min_dists)
                remaining.pop(remove_idx)

            return [copy.deepcopy(combined[i]) for i in remaining]

    def _binary_tournament(self, population):
        i, j = np.random.choice(len(population), 2, replace=False)
        if population[i].crowding_distance > population[j].crowding_distance:
            return population[i]
        else:
            return population[j]

    def _sbx_crossover(self, parent1, parent2, eta=15):
        child1 = Individual(self.config.n_segments)
        child2 = Individual(self.config.n_segments)

        for i in range(self.config.n_segments):
            if np.random.rand() <= 0.5:
                u = np.random.rand()
                if u <= 0.5:
                    beta = (2 * u) ** (1 / (eta + 1))
                else:
                    beta = (1 / (2 * (1 - u))) ** (1 / (eta + 1))

                child1.genes[i] = 0.5 * ((1 + beta) * parent1.genes[i] +
                                         (1 - beta) * parent2.genes[i])
                child2.genes[i] = 0.5 * ((1 - beta) * parent1.genes[i] +
                                         (1 + beta) * parent2.genes[i])
                child1.genes[i] = child1.genes[i] % 360
                child2.genes[i] = child2.genes[i] % 360
            else:
                child1.genes[i] = parent1.genes[i]
                child2.genes[i] = parent2.genes[i]

        return child1, child2

    def _polynomial_mutation(self, individual):
        """带平滑的变异"""
        smooth_mutation(individual, self.config.n_segments, self.config.pm)

    def evolve(self):
        """SPEA2主循环（CDP版）"""
        print(f"[SPEA2] 初始化 (种群={self.config.pop_size}, "
              f"存档={self.archive_size})")

        self.population = self.initialize_population()
        self.archive = []

        history = {
            'best_cost': [],
            'best_time': [],
            'pareto_fronts': [],
        }

        for gen in range(self.config.max_gen):
            combined = self.population + self.archive
            fitness = self._compute_fitness(combined)
            self.archive = self._environmental_selection(combined, fitness)
            self._compute_fitness(self.archive)

            new_population = []
            while len(new_population) < self.config.pop_size:
                parent1 = self._binary_tournament(self.archive)
                parent2 = self._binary_tournament(self.archive)

                if np.random.rand() < self.config.pc:
                    child1, child2 = self._sbx_crossover(parent1, parent2)
                else:
                    child1 = copy.deepcopy(parent1)
                    child2 = copy.deepcopy(parent2)

                self._polynomial_mutation(child1)
                self._polynomial_mutation(child2)
                self.problem.evaluate(child1)
                self.problem.evaluate(child2)
                new_population.extend([child1, child2])

            self.population = new_population[:self.config.pop_size]

            # 记录历史（CDP + raw_objectives）
            pf = extract_pareto_front_cdp(self.archive)
            feas = [x for x in pf if x.constraint_violation < 1000]

            if feas:
                best_cost = min(ind.raw_objectives[0] for ind in feas)
                best_time = min(ind.raw_objectives[1] for ind in feas)
            elif pf:
                best_ind = min(pf, key=lambda x: x.constraint_violation)
                best_cost = best_ind.raw_objectives[0]
                best_time = best_ind.raw_objectives[1]
            else:
                best_cost = min(ind.raw_objectives[0] for ind in self.archive)
                best_time = min(ind.raw_objectives[1] for ind in self.archive)

            history['best_cost'].append(best_cost)
            history['best_time'].append(best_time)
            history['pareto_fronts'].append(copy.deepcopy(pf if pf else self.archive))

            if (gen + 1) % 20 == 0:
                n_feas = len(feas) if feas else 0
                print(f"[SPEA2] Gen {gen + 1}/{self.config.max_gen} - "
                      f"Archive: {len(self.archive)} | PF: {len(pf)} | Feas: {n_feas} | "
                      f"Cost: {best_cost:.0f} | Time: {best_time:.1f}h")

        self.best_solutions = extract_pareto_front_cdp(self.archive)
        feasible = [x for x in self.best_solutions if x.constraint_violation < 1000]
        if feasible:
            self.best_solutions = feasible
        elif self.best_solutions:
            self.best_solutions = sorted(self.best_solutions,
                                         key=lambda x: x.constraint_violation)[:10]
        else:
            self.best_solutions = self.archive

        print(f"[SPEA2] 完成, Pareto前沿: {len(self.best_solutions)}")
        return history


# ==================== MOPSO算法（CDP修复版）====================
class MOPSO:
    """
    MOPSO - 多目标粒子群优化算法（CDP修复版）
    """

    def __init__(self, problem, opt_config=None):
        self.problem = problem
        self.config = opt_config if opt_config else config
        self.best_solutions = []

        self.w_max = 0.9
        self.w_min = 0.4
        self.c1 = 1.5
        self.c2 = 1.5
        self.v_max = 30.0
        self.archive_size = self.config.pop_size
        self.n_grids = 10

    def _update_archive(self, archive, new_particles):
        """更新外部存档（CDP版）"""
        candidates = archive + new_particles

        non_dominated = []
        for i, p in enumerate(candidates):
            dominated = False
            for j, q in enumerate(candidates):
                if i != j and cdp_dominates(q, p):
                    dominated = True
                    break
            if not dominated:
                non_dominated.append(p)

        if len(non_dominated) > self.archive_size:
            self._compute_crowding(non_dominated)
            non_dominated.sort(key=lambda x: x.crowding_distance, reverse=True)
            non_dominated = non_dominated[:self.archive_size]

        return non_dominated

    def _compute_crowding(self, population):
        """拥挤度距离（基于raw_objectives）"""
        crowding_distance_raw(population)

    def _select_leader(self, archive):
        if len(archive) == 0:
            return None

        self._compute_crowding(archive)

        distances = np.array([ind.crowding_distance for ind in archive])
        distances = np.where(np.isinf(distances), 1e6, distances)
        distances = np.maximum(distances, 1e-10)

        probabilities = distances / distances.sum()
        idx = np.random.choice(len(archive), p=probabilities)
        return archive[idx]

    def evolve(self):
        """MOPSO主循环（CDP版）"""
        print(f"[MOPSO] 初始化 (种群={self.config.pop_size}, "
              f"w=[{self.w_min}, {self.w_max}], c1={self.c1}, c2={self.c2})")

        n_pop = self.config.pop_size
        n_vars = self.config.n_segments

        # 使用共享智能初始化
        print("  [MOPSO] 智能初始化...")
        particles = smart_initialize(self.problem, n_pop, n_vars)

        velocities = np.zeros((n_pop, n_vars))
        pbest = []
        for i in range(n_pop):
            pbest.append(copy.deepcopy(particles[i]))
            velocities[i] = np.random.uniform(-self.v_max / 2, self.v_max / 2, n_vars)

        archive = self._update_archive([], particles)

        history = {
            'best_cost': [],
            'best_time': [],
            'pareto_fronts': [],
        }

        for gen in range(self.config.max_gen):
            w = self.w_max - (self.w_max - self.w_min) * gen / self.config.max_gen

            for i in range(n_pop):
                leader = self._select_leader(archive)
                if leader is None:
                    leader = pbest[i]

                r1 = np.random.rand(n_vars)
                r2 = np.random.rand(n_vars)

                velocities[i] = (w * velocities[i] +
                                 self.c1 * r1 * self._angle_diff(
                            pbest[i].genes, particles[i].genes) +
                                 self.c2 * r2 * self._angle_diff(
                            leader.genes, particles[i].genes))

                velocities[i] = np.clip(velocities[i], -self.v_max, self.v_max)
                particles[i].genes = (particles[i].genes + velocities[i]) % 360

                # 变异（带平滑）
                mutation_rate = self.config.pm * (1 - gen / self.config.max_gen)
                smooth_mutation(particles[i], n_vars, mutation_rate)

                self.problem.evaluate(particles[i])

                # 更新个体最优（CDP）
                if cdp_dominates(particles[i], pbest[i]):
                    pbest[i] = copy.deepcopy(particles[i])
                elif not cdp_dominates(pbest[i], particles[i]):
                    if np.random.rand() < 0.5:
                        pbest[i] = copy.deepcopy(particles[i])

            archive = self._update_archive(archive, particles)

            # 记录历史（raw_objectives）
            feas = [x for x in archive if x.constraint_violation < 1000]
            if feas:
                best_cost = min(ind.raw_objectives[0] for ind in feas)
                best_time = min(ind.raw_objectives[1] for ind in feas)
            elif archive:
                best_ind = min(archive, key=lambda x: x.constraint_violation)
                best_cost = best_ind.raw_objectives[0]
                best_time = best_ind.raw_objectives[1]
            else:
                best_cost = min(ind.raw_objectives[0] for ind in particles)
                best_time = min(ind.raw_objectives[1] for ind in particles)

            history['best_cost'].append(best_cost)
            history['best_time'].append(best_time)
            history['pareto_fronts'].append(copy.deepcopy(archive))

            if (gen + 1) % 20 == 0:
                n_feas = len(feas) if feas else 0
                print(f"[MOPSO] Gen {gen + 1}/{self.config.max_gen} - "
                      f"Archive: {len(archive)} | Feas: {n_feas} | "
                      f"Cost: {best_cost:.0f} | Time: {best_time:.1f}h")

        # 最终结果
        feasible = [x for x in archive if x.constraint_violation < 1000]
        if feasible:
            self.best_solutions = feasible
        elif archive:
            self.best_solutions = sorted(archive, key=lambda x: x.constraint_violation)[:10]
        else:
            self.best_solutions = particles

        print(f"[MOPSO] 完成, Pareto前沿: {len(self.best_solutions)}")
        return history

    def _angle_diff(self, a, b):
        diff = a - b
        diff = np.where(diff > 180, diff - 360, diff)
        diff = np.where(diff < -180, diff + 360, diff)
        return diff


# ==================== 性能指标计算（修复版）====================
class PerformanceMetrics:
    """多目标优化性能指标（修复版 - 统一使用raw_objectives）"""

    @staticmethod
    def _normalize_objectives(objs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        obj_min = objs.min(axis=0)
        obj_max = objs.max(axis=0)
        obj_range = obj_max - obj_min
        obj_range[obj_range == 0] = 1.0
        return (objs - obj_min) / obj_range, obj_min, obj_max

    @staticmethod
    def calculate_igd(pareto_front: List, reference_front: List) -> float:
        if len(pareto_front) == 0 or len(reference_front) == 0:
            return float('inf')

        pf_objs = np.array([ind.raw_objectives for ind in pareto_front])
        rf_objs = np.array([ind.raw_objectives for ind in reference_front])

        all_objs = np.vstack([pf_objs, rf_objs])
        all_norm, _, _ = PerformanceMetrics._normalize_objectives(all_objs)

        pf_norm = all_norm[:len(pf_objs)]
        rf_norm = all_norm[len(pf_objs):]

        distances = cdist(rf_norm, pf_norm, 'euclidean')
        min_distances = np.min(distances, axis=1)

        return np.mean(min_distances)

    @staticmethod
    def calculate_spacing(pareto_front: List) -> float:
        if len(pareto_front) < 2:
            return float('inf')

        objs = np.array([ind.raw_objectives for ind in pareto_front])
        objs_norm, _, _ = PerformanceMetrics._normalize_objectives(objs)

        sorted_idx = np.argsort(objs_norm[:, 0])
        sorted_objs = objs_norm[sorted_idx]

        consecutive_distances = []
        for i in range(len(sorted_objs) - 1):
            d = np.linalg.norm(sorted_objs[i + 1] - sorted_objs[i])
            consecutive_distances.append(d)

        if len(consecutive_distances) == 0:
            return 0.0

        d_mean = np.mean(consecutive_distances)
        spacing = np.sqrt(
            sum((d - d_mean) ** 2 for d in consecutive_distances) /
            max(len(consecutive_distances), 1)
        )
        return spacing

    @staticmethod
    def calculate_spread(pareto_front: List) -> float:
        if len(pareto_front) < 2:
            return float('inf')

        objs = np.array([ind.raw_objectives for ind in pareto_front])
        objs_norm, _, _ = PerformanceMetrics._normalize_objectives(objs)

        sorted_idx = np.argsort(objs_norm[:, 0])
        sorted_objs = objs_norm[sorted_idx]

        consecutive_distances = []
        for i in range(len(sorted_objs) - 1):
            d = np.linalg.norm(sorted_objs[i + 1] - sorted_objs[i])
            consecutive_distances.append(d)

        if len(consecutive_distances) == 0:
            return float('inf')

        d_mean = np.mean(consecutive_distances)
        d_f = np.linalg.norm(sorted_objs[0] - np.array([0, 0]))
        d_l = np.linalg.norm(sorted_objs[-1] - np.array([1, 1]))

        numerator = d_f + d_l + sum(abs(d - d_mean) for d in consecutive_distances)
        denominator = d_f + d_l + len(consecutive_distances) * d_mean

        if denominator == 0:
            return float('inf')

        return numerator / denominator

    @staticmethod
    def calculate_hypervolume(pareto_front: List, reference_point: List = None) -> float:
        """计算Hypervolume（统一参考点版）"""
        if len(pareto_front) == 0:
            return 0.0

        objs = np.array([ind.raw_objectives for ind in pareto_front])

        if reference_point is None:
            reference_point = np.max(objs, axis=0) * 1.1

        ref = np.array(reference_point)
        objs_norm, obj_min, obj_max = PerformanceMetrics._normalize_objectives(
            np.vstack([objs, ref.reshape(1, -1)])
        )
        objs_norm = objs_norm[:-1]
        ref_norm = np.array([1.1, 1.1])

        valid_mask = np.all(objs_norm < ref_norm, axis=1)
        if not np.any(valid_mask):
            return 0.0
        objs_norm = objs_norm[valid_mask]

        sorted_idx = np.argsort(objs_norm[:, 0])
        sorted_objs = objs_norm[sorted_idx]

        hv = 0.0
        for i in range(len(sorted_objs)):
            if i == len(sorted_objs) - 1:
                width = ref_norm[0] - sorted_objs[i, 0]
            else:
                width = sorted_objs[i + 1, 0] - sorted_objs[i, 0]
            height = ref_norm[1] - sorted_objs[i, 1]
            if height > 0 and width > 0:
                hv += width * height

        return hv

    @staticmethod
    def calculate_convergence(history: Dict) -> Dict:
        result = {}
        if 'best_cost' in history and history['best_cost']:
            costs = history['best_cost']
            result['final_cost'] = costs[-1]
            result['cost_improvement'] = (costs[0] - costs[-1]) / max(abs(costs[0]), 1e-6) * 100
        if 'best_time' in history and history['best_time']:
            times = history['best_time']
            result['final_time'] = times[-1]
            result['time_improvement'] = (times[0] - times[-1]) / max(abs(times[0]), 1e-6) * 100
        return result


# ==================== 多算法对比实验（增强版）====================
class AlgorithmComparison:
    """多算法对比实验框架（CDP统一版）"""

    ALGORITHM_REGISTRY = {
        'INSGA-II': INSGA_II,
        'NSGA-II': StandardNSGAII,
        'MOEA/D': MOEAD,
        'SPEA2': SPEA2,
        'MOPSO': MOPSO,
    }

    ALGORITHM_MARKERS = {
        'INSGA-II': ('o', 'tab:blue'),
        'NSGA-II': ('^', 'tab:orange'),
        'MOEA/D': ('s', 'tab:green'),
        'SPEA2': ('D', 'tab:red'),
        'MOPSO': ('p', 'tab:purple'),
    }

    @staticmethod
    def run_comparison(problem, opt_config, n_runs: int = 1,
                       algorithms: List[str] = None):
        if algorithms is None:
            algorithms = ['INSGA-II', 'NSGA-II', 'MOEA/D', 'SPEA2', 'MOPSO']

        print("=" * 80)
        print("多算法对比实验（CDP统一版）")
        print(f"参与算法: {', '.join(algorithms)}")
        print(f"独立运行次数: {n_runs}")
        print("=" * 80)

        all_results = {name: [] for name in algorithms}

        for run in range(n_runs):
            print(f"\n{'=' * 60}")
            print(f"第 {run + 1}/{n_runs} 次独立运行")
            print(f"{'=' * 60}")

            for alg_name in algorithms:
                print(f"\n运行 {alg_name}...")
                alg_class = AlgorithmComparison.ALGORITHM_REGISTRY[alg_name]
                alg = alg_class(problem, opt_config)
                history = alg.evolve()

                all_results[alg_name].append({
                    'pareto_front': alg.best_solutions,
                    'history': history,
                })

                n_feas = sum(1 for x in alg.best_solutions if x.constraint_violation < 1000)
                print(f"  {alg_name} Pareto前沿: {len(alg.best_solutions)} (可行: {n_feas})")

        return all_results

    @staticmethod
    def _compute_unified_reference_point(all_results):
        """计算所有算法统一的HV参考点"""
        all_objs = []
        for alg_name, runs in all_results.items():
            for result in runs:
                pf = result['pareto_front']
                for ind in pf:
                    all_objs.append(ind.raw_objectives.copy())

        if all_objs:
            all_objs = np.array(all_objs)
            return list(np.max(all_objs, axis=0) * 1.1)
        return None

    @staticmethod
    def plot_multi_comparison(all_results: Dict[str, List[Dict]],
                              save_path: str = None):
        """绘制多算法对比图表（修复版）"""
        algorithms = list(all_results.keys())
        n_algorithms = len(algorithms)
        n_runs = max(len(v) for v in all_results.values())

        # 计算统一参考点
        unified_ref = AlgorithmComparison._compute_unified_reference_point(all_results)

        fig = plt.figure(figsize=(20, 16))
        fig.suptitle('多算法对比分析（CDP统一版）', fontsize=18, fontweight='bold', y=0.98)

        # ==================== 1. Pareto前沿对比 ====================
        ax1 = plt.subplot(2, 3, 1)
        has_data = False

        for alg_name in algorithms:
            marker, color = AlgorithmComparison.ALGORITHM_MARKERS.get(
                alg_name, ('x', 'gray'))

            for i, result in enumerate(all_results[alg_name]):
                pf = result['pareto_front']
                if pf and len(pf) > 0:
                    has_data = True
                    # 使用 raw_objectives
                    costs = [ind.raw_objectives[0] for ind in pf]
                    times = [ind.raw_objectives[1] for ind in pf]
                    label = f'{alg_name}' if i == 0 else None
                    ax1.scatter(costs, times, alpha=0.6, s=40,
                                marker=marker, color=color, label=label)

        if has_data:
            ax1.set_xlabel('总成本 (USD)', fontsize=12)
            ax1.set_ylabel('总时间 (h)', fontsize=12)
            ax1.set_title('(a) Pareto前沿对比', fontsize=14, fontweight='bold')
            ax1.legend(fontsize=9, loc='best')
            ax1.grid(True, alpha=0.3)

        # ==================== 2. 成本收敛曲线 ====================
        ax2 = plt.subplot(2, 3, 2)
        for alg_name in algorithms:
            _, color = AlgorithmComparison.ALGORITHM_MARKERS.get(
                alg_name, ('x', 'gray'))

            all_costs = []
            for result in all_results[alg_name]:
                if 'best_cost' in result['history'] and result['history']['best_cost']:
                    all_costs.append(result['history']['best_cost'])

            if all_costs:
                min_len = min(len(c) for c in all_costs)
                costs_array = np.array([c[:min_len] for c in all_costs])
                mean_costs = np.mean(costs_array, axis=0)
                std_costs = np.std(costs_array, axis=0)
                gens = np.arange(1, min_len + 1)

                ax2.plot(gens, mean_costs, color=color, linewidth=2, label=alg_name)
                if n_runs > 1:
                    ax2.fill_between(gens, mean_costs - std_costs,
                                     mean_costs + std_costs, alpha=0.15, color=color)

        ax2.set_xlabel('迭代代数', fontsize=12)
        ax2.set_ylabel('最优成本 (USD)', fontsize=12)
        ax2.set_title('(b) 成本收敛曲线', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)

        # ==================== 3. 时间收敛曲线 ====================
        ax3 = plt.subplot(2, 3, 3)
        for alg_name in algorithms:
            _, color = AlgorithmComparison.ALGORITHM_MARKERS.get(
                alg_name, ('x', 'gray'))

            all_times = []
            for result in all_results[alg_name]:
                if 'best_time' in result['history'] and result['history']['best_time']:
                    all_times.append(result['history']['best_time'])

            if all_times:
                min_len = min(len(t) for t in all_times)
                times_array = np.array([t[:min_len] for t in all_times])
                mean_times = np.mean(times_array, axis=0)
                std_times = np.std(times_array, axis=0)
                gens = np.arange(1, min_len + 1)

                ax3.plot(gens, mean_times, color=color, linewidth=2, label=alg_name)
                if n_runs > 1:
                    ax3.fill_between(gens, mean_times - std_times,
                                     mean_times + std_times, alpha=0.15, color=color)

        ax3.set_xlabel('迭代代数', fontsize=12)
        ax3.set_ylabel('最优时间 (h)', fontsize=12)
        ax3.set_title('(c) 时间收敛曲线', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3)

        # ==================== 4. Hypervolume对比 ====================
        ax4 = plt.subplot(2, 3, 4)
        hv_data = {}
        for alg_name in algorithms:
            hvs = []
            for result in all_results[alg_name]:
                pf = result['pareto_front']
                if pf and len(pf) > 0:
                    hv = PerformanceMetrics.calculate_hypervolume(pf, unified_ref)
                    hvs.append(hv)
            hv_data[alg_name] = hvs

        valid_hv = {k: v for k, v in hv_data.items() if v}
        if valid_hv:
            labels = list(valid_hv.keys())
            data = list(valid_hv.values())
            colors = [AlgorithmComparison.ALGORITHM_MARKERS.get(
                l, ('x', 'gray'))[1] for l in labels]

            bp = ax4.boxplot(data, labels=labels, patch_artist=True, widths=0.5)
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.5)

            for i, (label, vals) in enumerate(valid_hv.items()):
                x = np.random.normal(i + 1, 0.04, len(vals))
                ax4.scatter(x, vals, alpha=0.7, s=30, color=colors[i], zorder=5)

        ax4.set_ylabel('Hypervolume', fontsize=12)
        ax4.set_title('(d) Hypervolume对比 (越大越好)', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')

        # ==================== 5. Spacing对比 ====================
        ax5 = plt.subplot(2, 3, 5)
        sp_data = {}
        for alg_name in algorithms:
            sps = []
            for result in all_results[alg_name]:
                pf = result['pareto_front']
                if pf and len(pf) >= 2:
                    sp = PerformanceMetrics.calculate_spacing(pf)
                    if sp != float('inf'):
                        sps.append(sp)
            sp_data[alg_name] = sps

        valid_sp = {k: v for k, v in sp_data.items() if v}
        if valid_sp:
            labels = list(valid_sp.keys())
            data = list(valid_sp.values())
            colors = [AlgorithmComparison.ALGORITHM_MARKERS.get(
                l, ('x', 'gray'))[1] for l in labels]

            bp = ax5.boxplot(data, labels=labels, patch_artist=True, widths=0.5)
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.5)

            for i, (label, vals) in enumerate(valid_sp.items()):
                x = np.random.normal(i + 1, 0.04, len(vals))
                ax5.scatter(x, vals, alpha=0.7, s=30, color=colors[i], zorder=5)

        ax5.set_ylabel('Spacing', fontsize=12)
        ax5.set_title('(e) Spacing对比 (越小越好)', fontsize=14, fontweight='bold')
        ax5.grid(True, alpha=0.3, axis='y')

        # ==================== 6. 性能汇总表 ====================
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')

        col_labels = ['指标'] + algorithms
        table_data = []

        # 平均最优成本（raw）
        row_cost = ['平均最优成本']
        for alg_name in algorithms:
            costs = []
            for r in all_results[alg_name]:
                pf = r['pareto_front']
                if pf and len(pf) > 0:
                    costs.append(min(ind.raw_objectives[0] for ind in pf))
            row_cost.append(f'{np.mean(costs):.0f}' if costs else 'N/A')
        table_data.append(row_cost)

        # 平均最优时间（raw）
        row_time = ['平均最优时间']
        for alg_name in algorithms:
            times = []
            for r in all_results[alg_name]:
                pf = r['pareto_front']
                if pf and len(pf) > 0:
                    times.append(min(ind.raw_objectives[1] for ind in pf))
            row_time.append(f'{np.mean(times):.1f}h' if times else 'N/A')
        table_data.append(row_time)

        # 平均前沿规模
        row_pf = ['平均前沿规模']
        for alg_name in algorithms:
            sizes = [len(r['pareto_front']) for r in all_results[alg_name]
                     if r['pareto_front']]
            row_pf.append(f'{np.mean(sizes):.1f}' if sizes else 'N/A')
        table_data.append(row_pf)

        # 平均HV（统一参考点）
        row_hv = ['平均HV']
        for alg_name in algorithms:
            hvs = hv_data.get(alg_name, [])
            row_hv.append(f'{np.mean(hvs):.4f}' if hvs else 'N/A')
        table_data.append(row_hv)

        # 平均Spacing
        row_sp = ['平均Spacing']
        for alg_name in algorithms:
            sps = sp_data.get(alg_name, [])
            row_sp.append(f'{np.mean(sps):.4f}' if sps else 'N/A')
        table_data.append(row_sp)

        table = ax6.table(cellText=table_data, colLabels=col_labels,
                          loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.8)

        for j in range(len(col_labels)):
            table[(0, j)].set_facecolor('#4CAF50')
            table[(0, j)].set_text_props(weight='bold', color='white')

        for i in range(1, len(table_data) + 1):
            for j in range(len(col_labels)):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')

        ax6.set_title('(f) 性能指标汇总', fontsize=14, fontweight='bold', pad=20)

        plt.tight_layout(rect=[0, 0, 1, 0.95])

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n对比图表已保存至: {save_path}")

        plt.show()
        return fig

    @staticmethod
    def print_statistical_summary(all_results: Dict[str, List[Dict]]):
        """打印统计汇总表"""
        algorithms = list(all_results.keys())
        n_runs = max(len(v) for v in all_results.values())

        # 计算统一参考点
        unified_ref = AlgorithmComparison._compute_unified_reference_point(all_results)

        print("\n" + "=" * 100)
        print("多算法统计汇总（均值 ± 标准差）- raw_objectives")
        print("=" * 100)

        metrics = {}
        for alg_name in algorithms:
            costs, times, hvs, spacings, spreads, pf_sizes = [], [], [], [], [], []

            for r in all_results[alg_name]:
                pf = r['pareto_front']
                if pf and len(pf) > 0:
                    costs.append(min(ind.raw_objectives[0] for ind in pf))
                    times.append(min(ind.raw_objectives[1] for ind in pf))
                    hvs.append(PerformanceMetrics.calculate_hypervolume(pf, unified_ref))
                    pf_sizes.append(len(pf))

                    if len(pf) >= 2:
                        sp = PerformanceMetrics.calculate_spacing(pf)
                        spacings.append(sp if sp != float('inf') else 0)
                        sd = PerformanceMetrics.calculate_spread(pf)
                        spreads.append(sd if sd != float('inf') else 0)

            metrics[alg_name] = {
                'cost': np.array(costs),
                'time': np.array(times),
                'hv': np.array(hvs),
                'spacing': np.array(spacings),
                'spread': np.array(spreads),
                'pf_size': np.array(pf_sizes),
            }

        metric_names = [
            ('cost', '最优成本(USD)', '越小越好'),
            ('time', '最优时间(h)', '越小越好'),
            ('hv', 'Hypervolume', '越大越好'),
            ('spacing', 'Spacing', '越小越好'),
            ('spread', 'Spread', '越小越好'),
            ('pf_size', '前沿规模', '越大越好'),
        ]

        header = f"{'指标':<20}"
        for alg_name in algorithms:
            header += f"{'|':>2} {alg_name:<22}"
        print(header)
        print("-" * (20 + 24 * len(algorithms)))

        for key, name, direction in metric_names:
            row = f"{name:<20}"
            for alg_name in algorithms:
                data = metrics[alg_name][key]
                if len(data) > 0:
                    mean_val = np.mean(data)
                    std_val = np.std(data) if len(data) > 1 else 0
                    if key in ['cost']:
                        row += f"| {mean_val:>10.0f} ± {std_val:<8.0f}"
                    elif key in ['time']:
                        row += f"| {mean_val:>10.1f} ± {std_val:<8.1f}"
                    elif key in ['pf_size']:
                        row += f"| {mean_val:>10.1f} ± {std_val:<8.1f}"
                    else:
                        row += f"| {mean_val:>10.4f} ± {std_val:<8.4f}"
                else:
                    row += f"|{'N/A':>22}"
            print(row)

        print("=" * 100)

        # Wilcoxon秩和检验
        if 'INSGA-II' in algorithms and n_runs >= 5:
            print("\nWilcoxon秩和检验（INSGA-II vs 其他算法，α=0.05）")
            print("-" * 80)

            try:
                from scipy.stats import ranksums

                base_alg = 'INSGA-II'
                for key, name, direction in metric_names:
                    base_data = metrics[base_alg][key]
                    if len(base_data) < 5:
                        continue

                    print(f"\n{name} ({direction}):")
                    for alg_name in algorithms:
                        if alg_name == base_alg:
                            continue
                        comp_data = metrics[alg_name][key]
                        if len(comp_data) < 5:
                            print(f"  vs {alg_name}: 数据不足")
                            continue

                        min_len = min(len(base_data), len(comp_data))
                        stat, p_value = ranksums(base_data[:min_len],
                                                 comp_data[:min_len])

                        base_mean = np.mean(base_data)
                        comp_mean = np.mean(comp_data)

                        if direction == '越大越好':
                            better = base_mean > comp_mean
                        else:
                            better = base_mean < comp_mean

                        sig = "显著" if p_value < 0.05 else "不显著"
                        win = "INSGA-II胜" if better else f"{alg_name}胜"

                        print(f"  vs {alg_name}: p={p_value:.4f} ({sig}) - "
                              f"INSGA-II={base_mean:.4f}, "
                              f"{alg_name}={comp_mean:.4f} → {win}")

            except ImportError:
                print("  安装scipy以启用统计检验")

        print("\n" + "=" * 100)

    # ==================== 兼容旧接口 ====================
    @staticmethod
    def run_comparison_legacy(problem, opt_config, n_runs: int = 1):
        all_results = AlgorithmComparison.run_comparison(
            problem, opt_config, n_runs,
            algorithms=['INSGA-II', 'NSGA-II']
        )
        return all_results['INSGA-II'], all_results['NSGA-II']

    @staticmethod
    def plot_comparison(insga_results, nsga_results, save_path=None):
        all_results = {
            'INSGA-II': insga_results,
            'NSGA-II': nsga_results,
        }
        return AlgorithmComparison.plot_multi_comparison(all_results, save_path)