import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import copy
from scipy.spatial.distance import cdist

# 导入所有需要的类
from insga2_core import INSGA_II, Individual, RouteProblem, OptimizationConfig, config

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ==================== 标准NSGA-II（修复版）====================
class StandardNSGAII:
    """标准NSGA-II算法（修复版 - 使用传统Pareto支配）"""

    def __init__(self, problem, opt_config=None):
        self.problem = problem
        self.config = opt_config if opt_config else config
        self.population = []
        self.best_solutions = []

    def initialize_population(self):
        """初始化种群"""
        population = []
        base_heading = self.problem.base_heading

        for _ in range(self.config.pop_size):
            ind = Individual(self.config.n_segments)

            offsets = np.random.uniform(-30, 30, self.config.n_segments)
            ind.genes = (base_heading + offsets) % 360

            self.problem.evaluate(ind)
            population.append(ind)

        return population

    def _traditional_dominates(self, p: Individual, q: Individual) -> bool:
        """
        【修复核心】传统Pareto支配判断

        使用 objectives（含惩罚）而非 raw_objectives，
        确保与INSGA-II在最终结果上可比。

        但排序逻辑是纯Pareto支配，不使用ε约束。
        """
        # 使用objectives进行比较（与INSGA-II的最终结果对齐）
        p_objs = p.objectives
        q_objs = q.objectives

        better = False
        for i in range(len(p_objs)):
            if p_objs[i] > q_objs[i]:
                return False  # p在某个目标上更差
            elif p_objs[i] < q_objs[i]:
                better = True  # p在某个目标上更好

        return better  # p支配q当且仅当：至少一个更好，其他不差

    def fast_non_dominated_sort(self, population):
        """快速非支配排序（使用传统Pareto支配）"""
        fronts = [[]]

        for p in population:
            p.domination_count = 0
            p.dominated_solutions = []

            for q in population:
                # 【修复】使用传统支配判断
                if self._traditional_dominates(p, q):
                    p.dominated_solutions.append(q)
                elif self._traditional_dominates(q, p):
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
        """拥挤度距离计算"""
        if len(front) == 0:
            return

        n_obj = len(front[0].objectives)
        for ind in front:
            ind.crowding_distance = 0.0

        for m in range(n_obj):
            front.sort(key=lambda x: x.objectives[m])

            obj_range = front[-1].objectives[m] - front[0].objectives[m]
            if obj_range == 0:
                continue

            front[0].crowding_distance = float('inf')
            front[-1].crowding_distance = float('inf')

            for i in range(1, len(front) - 1):
                front[i].crowding_distance += (
                        (front[i + 1].objectives[m] - front[i - 1].objectives[m]) / obj_range
                )

    def tournament_selection(self, population):
        """标准锦标赛选择"""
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
        """多项式变异"""
        for i in range(self.config.n_segments):
            if np.random.rand() < self.config.pm:
                delta = np.random.uniform(-30, 30)
                individual.genes[i] = (individual.genes[i] + delta) % 360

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
        """标准NSGA-II主循环"""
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

            if fronts[0]:
                best_cost = min(ind.objectives[0] for ind in fronts[0])
                best_time = min(ind.objectives[1] for ind in fronts[0])
                history['best_cost'].append(best_cost)
                history['best_time'].append(best_time)
                history['pareto_fronts'].append(copy.deepcopy(fronts[0]))

            if (gen + 1) % 20 == 0:
                print(f"[标准NSGA-II] Generation {gen + 1}/{self.config.max_gen} - "
                      f"Front Size: {len(fronts[0])} - "
                      f"Best Cost: {best_cost:.2f} - Best Time: {best_time:.2f}")

        fronts = self.fast_non_dominated_sort(self.population)
        self.best_solutions = fronts[0]

        return history


# ==================== 性能指标计算（修复版） ====================
class PerformanceMetrics:
    """多目标优化性能指标（修复版 - 归一化处理）"""

    @staticmethod
    def _normalize_objectives(objs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        obj_min = np.min(objs, axis=0)
        obj_max = np.max(objs, axis=0)

        # 避免除零
        obj_range = obj_max - obj_min
        obj_range[obj_range == 0] = 1.0

        normalized = (objs - obj_min) / obj_range
        return normalized, obj_min, obj_max

    @staticmethod
    def calculate_igd(pareto_front: List, reference_front: List) -> float:
        if len(pareto_front) == 0 or len(reference_front) == 0:
            return float('inf')

        pf_objs = np.array([ind.objectives for ind in pareto_front])
        ref_objs = np.array([ind.objectives for ind in reference_front])

        # 合并后归一化
        all_objs = np.vstack([pf_objs, ref_objs])
        all_norm, _, _ = PerformanceMetrics._normalize_objectives(all_objs)

        pf_norm = all_norm[:len(pf_objs)]
        ref_norm = all_norm[len(pf_objs):]

        distances = cdist(ref_norm, pf_norm, metric='euclidean')
        min_distances = np.min(distances, axis=1)

        igd = np.mean(min_distances)
        return igd

    @staticmethod
    def calculate_spacing(pareto_front: List) -> float:
        if len(pareto_front) < 2:
            print(f"  [Spacing警告] Pareto前沿只有{len(pareto_front)}个解，返回0")
            return 0.0

        objs = np.array([ind.objectives for ind in pareto_front])

        # 【修复核心】归一化目标值
        objs_norm, obj_min, obj_max = PerformanceMetrics._normalize_objectives(objs)

        # 打印调试信息
        print(f"  [Spacing调试] 前沿规模={len(pareto_front)}, "
              f"成本范围=[{obj_min[0]:.1f}, {obj_max[0]:.1f}], "
              f"时间范围=[{obj_min[1]:.2f}, {obj_max[1]:.2f}]")

        # 计算归一化空间中的距离
        distances = cdist(objs_norm, objs_norm, metric='euclidean')
        np.fill_diagonal(distances, np.inf)
        min_distances = np.min(distances, axis=1)

        mean_dist = np.mean(min_distances)
        spacing = np.sqrt(np.mean((min_distances - mean_dist) ** 2))

        print(f"  [Spacing调试] 平均最近距离={mean_dist:.4f}, Spacing={spacing:.4f}")

        return spacing

    @staticmethod
    def calculate_spread(pareto_front: List) -> float:
        if len(pareto_front) < 2:
            return float('inf')

        objs = np.array([ind.objectives for ind in pareto_front])
        objs_norm, _, _ = PerformanceMetrics._normalize_objectives(objs)

        # 按第一个目标排序
        sorted_idx = np.argsort(objs_norm[:, 0])
        sorted_objs = objs_norm[sorted_idx]

        # 计算连续解之间的距离
        consecutive_distances = []
        for i in range(len(sorted_objs) - 1):
            d = np.linalg.norm(sorted_objs[i + 1] - sorted_objs[i])
            consecutive_distances.append(d)

        if not consecutive_distances:
            return float('inf')

        d_mean = np.mean(consecutive_distances)

        # 计算极端解到理想点的距离
        d_f = np.linalg.norm(sorted_objs[0] - np.array([0, 0]))  # 到原点
        d_l = np.linalg.norm(sorted_objs[-1] - np.array([1, 1]))  # 到(1,1)

        # Spread公式
        numerator = d_f + d_l + sum(abs(d - d_mean) for d in consecutive_distances)
        denominator = d_f + d_l + len(consecutive_distances) * d_mean

        if denominator == 0:
            return float('inf')

        spread = numerator / denominator
        return spread

    @staticmethod
    def calculate_hypervolume(pareto_front: List, reference_point: List = None) -> float:
        """计算Hypervolume（修复版 - 自动确定参考点）"""
        if len(pareto_front) == 0:
            return 0.0

        objs = np.array([ind.objectives for ind in pareto_front])

        # 【修复】如果没有指定参考点，使用最大值的1.1倍
        if reference_point is None:
            reference_point = np.max(objs, axis=0) * 1.1

        ref = np.array(reference_point)

        # 归一化
        objs_norm, obj_min, obj_max = PerformanceMetrics._normalize_objectives(
            np.vstack([objs, ref.reshape(1, -1)])
        )
        objs_norm = objs_norm[:-1]  # 去掉参考点
        ref_norm = objs_norm[-1] if len(objs_norm) > 0 else np.array([1.1, 1.1])
        ref_norm = np.array([1.1, 1.1])  # 归一化后参考点固定为(1.1, 1.1)

        # 过滤掉超过参考点的解
        valid_mask = np.all(objs_norm < ref_norm, axis=1)
        if not np.any(valid_mask):
            return 0.0

        objs_norm = objs_norm[valid_mask]

        # 按第一个目标排序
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
        """计算收敛性指标"""
        best_costs = history['best_cost']
        best_times = history['best_time']

        if len(best_costs) == 0:
            return {}

        return {
            'cost_improvement': (best_costs[0] - best_costs[-1]) / best_costs[0] * 100,
            'time_improvement': (best_times[0] - best_times[-1]) / best_times[0] * 100,
            'final_best_cost': best_costs[-1],
            'final_best_time': best_times[-1],
        }


# ==================== 算法对比实验（修复版） ====================
class AlgorithmComparison:
    """INSGA-II vs 标准NSGA-II 对比实验（修复版）"""

    @staticmethod
    def run_comparison(problem, opt_config, n_runs: int = 1):
        """运行对比实验"""
        print("=" * 80)
        print("开始算法对比实验（修复版 - 使用一致的支配判断）")
        print(f"独立运行次数: {n_runs}")
        print("=" * 80)

        insga_results = []
        nsga_results = []

        for run in range(n_runs):
            print(f"\n第 {run + 1}/{n_runs} 次运行")
            print("-" * 80)

            print("\n运行 INSGA-II...")
            insga = INSGA_II(problem, opt_config)
            insga_history = insga.evolve()
            insga_results.append({
                'pareto_front': insga.best_solutions,
                'history': insga_history,
            })
            print(f"  INSGA-II Pareto前沿规模: {len(insga.best_solutions)}")

            print("\n运行 标准NSGA-II（修复版）...")
            nsga = StandardNSGAII(problem, opt_config)
            nsga_history = nsga.evolve()
            nsga_results.append({
                'pareto_front': nsga.best_solutions,
                'history': nsga_history,
            })
            print(f"  NSGA-II Pareto前沿规模: {len(nsga.best_solutions)}")

        return insga_results, nsga_results

    @staticmethod
    def plot_comparison(insga_results: List[Dict], nsga_results: List[Dict],
                        save_path: str = None):
        """绘制对比图表（修复版 - 增强空数据处理）"""
        fig = plt.figure(figsize=(18, 14))

        # ==================== 1. Pareto前沿对比 ====================
        ax1 = plt.subplot(2, 3, 1)

        has_insga_data = False
        has_nsga_data = False

        for i, result in enumerate(insga_results):
            pf = result['pareto_front']
            if pf and len(pf) > 0:
                has_insga_data = True
                costs = [ind.objectives[0] for ind in pf]
                times = [ind.objectives[1] for ind in pf]
                ax1.scatter(costs, times, alpha=0.6, s=50, label=f'INSGA-II Run{i + 1}')

        for i, result in enumerate(nsga_results):
            pf = result['pareto_front']
            if pf and len(pf) > 0:
                has_nsga_data = True
                costs = [ind.objectives[0] for ind in pf]
                times = [ind.objectives[1] for ind in pf]
                ax1.scatter(costs, times, alpha=0.6, s=50, marker='^',
                            label=f'NSGA-II Run{i + 1}')

        ax1.set_xlabel('运营成本 (USD)', fontsize=12)
        ax1.set_ylabel('航行时间 (小时)', fontsize=12)
        ax1.set_title('Pareto前沿对比', fontsize=14, fontweight='bold')
        if has_insga_data or has_nsga_data:
            ax1.legend()
        else:
            ax1.text(0.5, 0.5, '无有效数据', ha='center', va='center',
                     transform=ax1.transAxes, fontsize=14, color='red')
        ax1.grid(True, alpha=0.3)

        # ==================== 2. 收敛曲线 - 成本 ====================
        ax2 = plt.subplot(2, 3, 2)

        for i, result in enumerate(insga_results):
            if result['history']['best_cost']:
                ax2.plot(result['history']['best_cost'], linewidth=2,
                         label=f'INSGA-II Run{i + 1}')

        for i, result in enumerate(nsga_results):
            if result['history']['best_cost']:
                ax2.plot(result['history']['best_cost'], linewidth=2, linestyle='--',
                         label=f'NSGA-II Run{i + 1}')

        ax2.set_xlabel('代数', fontsize=12)
        ax2.set_ylabel('最优成本 (USD)', fontsize=12)
        ax2.set_title('成本收敛曲线', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # ==================== 3. 收敛曲线 - 时间 ====================
        ax3 = plt.subplot(2, 3, 3)

        for i, result in enumerate(insga_results):
            if result['history']['best_time']:
                ax3.plot(result['history']['best_time'], linewidth=2,
                         label=f'INSGA-II Run{i + 1}')

        for i, result in enumerate(nsga_results):
            if result['history']['best_time']:
                ax3.plot(result['history']['best_time'], linewidth=2, linestyle='--',
                         label=f'NSGA-II Run{i + 1}')

        ax3.set_xlabel('代数', fontsize=12)
        ax3.set_ylabel('最优时间 (小时)', fontsize=12)
        ax3.set_title('时间收敛曲线', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # ==================== 4. IGD指标对比（修复版） ====================
        ax4 = plt.subplot(2, 3, 4)

        # 合并所有解作为参考前沿
        all_solutions = []
        for result in insga_results + nsga_results:
            if result['pareto_front']:
                all_solutions.extend(result['pareto_front'])

        if all_solutions and insga_results[0]['history']['pareto_fronts']:
            n_generations = len(insga_results[0]['history']['pareto_fronts'])
            insga_igd_avg = []
            nsga_igd_avg = []

            for gen in range(n_generations):
                gen_insga_igd = []
                gen_nsga_igd = []

                for result in insga_results:
                    if gen < len(result['history']['pareto_fronts']):
                        pf = result['history']['pareto_fronts'][gen]
                        if pf and len(pf) > 0:
                            igd = PerformanceMetrics.calculate_igd(pf, all_solutions)
                            if igd != float('inf'):
                                gen_insga_igd.append(igd)

                for result in nsga_results:
                    if gen < len(result['history']['pareto_fronts']):
                        pf = result['history']['pareto_fronts'][gen]
                        if pf and len(pf) > 0:
                            igd = PerformanceMetrics.calculate_igd(pf, all_solutions)
                            if igd != float('inf'):
                                gen_nsga_igd.append(igd)

                insga_igd_avg.append(np.mean(gen_insga_igd) if gen_insga_igd else np.nan)
                nsga_igd_avg.append(np.mean(gen_nsga_igd) if gen_nsga_igd else np.nan)

            generations = range(n_generations)
            ax4.plot(generations, insga_igd_avg, linewidth=2, label='INSGA-II')
            ax4.plot(generations, nsga_igd_avg, linewidth=2, linestyle='--', label='NSGA-II')
        else:
            ax4.text(0.5, 0.5, '无有效数据计算IGD', ha='center', va='center',
                     transform=ax4.transAxes, fontsize=12, color='red')

        ax4.set_xlabel('代数', fontsize=12)
        ax4.set_ylabel('IGD (归一化)', fontsize=12)
        ax4.set_title('IGD指标对比 (越小越好)', fontsize=14, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # ==================== 5. Spacing指标对比（修复版） ====================
        ax5 = plt.subplot(2, 3, 5)

        print("\n计算Spacing指标...")
        print("-" * 40)

        insga_spacing = []
        for i, result in enumerate(insga_results):
            if result['pareto_front'] and len(result['pareto_front']) >= 2:
                print(f"INSGA-II Run{i + 1}:")
                sp = PerformanceMetrics.calculate_spacing(result['pareto_front'])
                insga_spacing.append(sp)
            else:
                print(f"INSGA-II Run{i + 1}: 前沿规模不足，跳过")
                insga_spacing.append(0)

        nsga_spacing = []
        for i, result in enumerate(nsga_results):
            if result['pareto_front'] and len(result['pareto_front']) >= 2:
                print(f"NSGA-II Run{i + 1}:")
                sp = PerformanceMetrics.calculate_spacing(result['pareto_front'])
                nsga_spacing.append(sp)
            else:
                print(f"NSGA-II Run{i + 1}: 前沿规模不足，跳过")
                nsga_spacing.append(0)

        print("-" * 40)

        # 【修复】即使部分为0也绘图
        if insga_spacing or nsga_spacing:
            n_runs = max(len(insga_spacing), len(nsga_spacing))
            x_pos = np.arange(n_runs)
            width = 0.35

            # 填充到相同长度
            while len(insga_spacing) < n_runs:
                insga_spacing.append(0)
            while len(nsga_spacing) < n_runs:
                nsga_spacing.append(0)

            bars1 = ax5.bar(x_pos - width / 2, insga_spacing, width,
                            label='INSGA-II', alpha=0.8, color='steelblue')
            bars2 = ax5.bar(x_pos + width / 2, nsga_spacing, width,
                            label='NSGA-II', alpha=0.8, color='coral')

            # 添加数值标签
            for bar, val in zip(bars1, insga_spacing):
                if val > 0:
                    ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                             f'{val:.3f}', ha='center', va='bottom', fontsize=9)
            for bar, val in zip(bars2, nsga_spacing):
                if val > 0:
                    ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                             f'{val:.3f}', ha='center', va='bottom', fontsize=9)

            ax5.set_xlabel('运行次数', fontsize=12)
            ax5.set_ylabel('Spacing (归一化)', fontsize=12)
            ax5.set_title('Spacing指标对比 (越小越好)', fontsize=14, fontweight='bold')
            ax5.set_xticks(x_pos)
            ax5.set_xticklabels([f'Run{i + 1}' for i in range(n_runs)])
            ax5.legend()
            ax5.grid(True, alpha=0.3, axis='y')
        else:
            ax5.text(0.5, 0.5, '无有效数据计算Spacing', ha='center', va='center',
                     transform=ax5.transAxes, fontsize=12, color='red')

        # ==================== 6. 性能汇总表 ====================
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')

        # 计算平均指标
        insga_costs = [min(ind.objectives[0] for ind in r['pareto_front'])
                       for r in insga_results if r['pareto_front'] and len(r['pareto_front']) > 0]
        nsga_costs = [min(ind.objectives[0] for ind in r['pareto_front'])
                      for r in nsga_results if r['pareto_front'] and len(r['pareto_front']) > 0]

        insga_times = [min(ind.objectives[1] for ind in r['pareto_front'])
                       for r in insga_results if r['pareto_front'] and len(r['pareto_front']) > 0]
        nsga_times = [min(ind.objectives[1] for ind in r['pareto_front'])
                      for r in nsga_results if r['pareto_front'] and len(r['pareto_front']) > 0]

        insga_pf_sizes = [len(r['pareto_front']) for r in insga_results if r['pareto_front']]
        nsga_pf_sizes = [len(r['pareto_front']) for r in nsga_results if r['pareto_front']]

        # 【新增】计算Hypervolume
        insga_hv = [PerformanceMetrics.calculate_hypervolume(r['pareto_front'])
                    for r in insga_results if r['pareto_front'] and len(r['pareto_front']) > 0]
        nsga_hv = [PerformanceMetrics.calculate_hypervolume(r['pareto_front'])
                   for r in nsga_results if r['pareto_front'] and len(r['pareto_front']) > 0]

        if insga_costs and nsga_costs:
            insga_avg_cost = np.mean(insga_costs)
            nsga_avg_cost = np.mean(nsga_costs)
            insga_avg_time = np.mean(insga_times)
            nsga_avg_time = np.mean(nsga_times)
            insga_avg_pf_size = np.mean(insga_pf_sizes)
            nsga_avg_pf_size = np.mean(nsga_pf_sizes)

            cost_improve = (nsga_avg_cost - insga_avg_cost) / nsga_avg_cost * 100
            time_improve = (nsga_avg_time - insga_avg_time) / nsga_avg_time * 100
            pf_improve = (insga_avg_pf_size - nsga_avg_pf_size) / max(nsga_avg_pf_size, 1) * 100

            table_data = [
                ['指标', 'INSGA-II', 'NSGA-II', '改进%'],
                ['平均最优成本 (USD)', f'{insga_avg_cost:.2f}', f'{nsga_avg_cost:.2f}',
                 f'{cost_improve:+.2f}%'],
                ['平均最优时间 (h)', f'{insga_avg_time:.2f}', f'{nsga_avg_time:.2f}',
                 f'{time_improve:+.2f}%'],
                ['平均Pareto前沿规模', f'{insga_avg_pf_size:.1f}', f'{nsga_avg_pf_size:.1f}',
                 f'{pf_improve:+.2f}%'],
            ]

            # 添加Spacing
            insga_spacing_valid = [s for s in insga_spacing if s > 0]
            nsga_spacing_valid = [s for s in nsga_spacing if s > 0]
            if insga_spacing_valid and nsga_spacing_valid:
                insga_sp_mean = np.mean(insga_spacing_valid)
                nsga_sp_mean = np.mean(nsga_spacing_valid)
                spacing_improve = (nsga_sp_mean - insga_sp_mean) / max(nsga_sp_mean, 0.001) * 100
                table_data.append(['平均Spacing', f'{insga_sp_mean:.4f}',
                                   f'{nsga_sp_mean:.4f}', f'{spacing_improve:+.2f}%'])

            # 添加Hypervolume
            if insga_hv and nsga_hv:
                insga_hv_mean = np.mean(insga_hv)
                nsga_hv_mean = np.mean(nsga_hv)
                hv_improve = (insga_hv_mean - nsga_hv_mean) / max(nsga_hv_mean, 0.001) * 100
                table_data.append(['平均Hypervolume', f'{insga_hv_mean:.4f}',
                                   f'{nsga_hv_mean:.4f}', f'{hv_improve:+.2f}%'])

            table = ax6.table(cellText=table_data, loc='center', cellLoc='center',
                              colWidths=[0.3, 0.25, 0.25, 0.2])
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 2)

            # 表头样式
            for i in range(4):
                table[(0, i)].set_facecolor('#4CAF50')
                table[(0, i)].set_text_props(weight='bold', color='white')

            # 根据改进情况着色
            for row in range(1, len(table_data)):
                improve_str = table_data[row][3]
                try:
                    improve_val = float(improve_str.replace('%', '').replace('+', ''))
                    if improve_val > 0:
                        table[(row, 3)].set_facecolor('#c8e6c9')  # 浅绿
                    elif improve_val < 0:
                        table[(row, 3)].set_facecolor('#ffcdd2')  # 浅红
                except:
                    pass

        else:
            ax6.text(0.5, 0.5, '数据不足，无法生成汇总表', ha='center', va='center',
                     transform=ax6.transAxes, fontsize=12, color='red')

        ax6.set_title('性能指标汇总', fontsize=14, fontweight='bold', pad=20)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n对比图表已保存至: {save_path}")

        plt.show()


# ==================== 使用示例 ====================
if __name__ == "__main__":
    print("算法对比与性能分析工具（修复版）已加载")
    print("=" * 60)
    print("修复内容:")
    print("1. ✓ Spacing/IGD计算增加目标值归一化")
    print("2. ✓ 空数据处理增强（不再出现空图）")
    print("3. ✓ 新增Spread指标和Hypervolume")
    print("4. ✓ 增加调试输出帮助定位问题")
    print("5. ✓ 汇总表根据改进情况着色")
    print("6. ✓ 【新增修复】StandardNSGAII使用传统Pareto支配判断")
    print("=" * 60)