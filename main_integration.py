import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

# 导入各模块
from era5_data_loader import ERA5DataLoader
from ship_performance_model import ShipParameters, ShipPerformanceModel
from weather_impact_model import WeatherImpactModel
from insga2_core import INSGA_II, RouteProblem, Individual, OptimizationConfig, config, ResultPlotter
from rolling_optimizer import DynamicRouteOptimizer, RouteVisualizer
from comparison_tools import (StandardNSGAII, MOEAD, SPEA2, MOPSO,
                               PerformanceMetrics, AlgorithmComparison)
from gebco_processor_layered import GEBCOProcessorLayered

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 预定义测试航线 ====================
TEST_ROUTES = {
    '1': {
        'name': '上海 → 宁波 (超短距离测试)',
        'start': (121.5, 31.2),
        'end': (121.8, 29.9),
        'distance_nm': 150
    },
    '2': {
        'name': '上海 → 高雄 (短距离测试)',
        'start': (121.5, 31.2),
        'end': (120.3, 22.6),
        'distance_nm': 500
    },
    '3': {
        'name': '上海 → 马尼拉 (中短距离)',
        'start': (121.5, 31.2),
        'end': (120.9, 14.6),
        'distance_nm': 1000
    },
    '4': {
        'name': '上海 → 胡志明市 (中等距离)',
        'start': (121.5, 31.2),
        'end': (106.7, 10.8),
        'distance_nm': 1500
    },
    '5': {
        'name': '上海 → 新加坡 (完整航线)',
        'start': (121.5, 31.2),
        'end': (103.85, 1.27),
        'distance_nm': 2200
    }
}


class ShipRouteOptimizationPipeline:
    """完整的船舶航线优化流程（双栅格版）"""

    def __init__(self, weather_nc_path: str, wave_nc_path: str,
                 gebco_npy_path: str = None,
                 gebco_tif_path: str = None,
                 start_pos: tuple = None,
                 end_pos: tuple = None):

        self.weather_nc_path = weather_nc_path
        self.wave_nc_path = wave_nc_path
        self.gebco_npy_path = gebco_npy_path
        self.gebco_tif_path = gebco_tif_path

        # 港口位置
        self.start_pos = start_pos if start_pos else (121.5, 31.2)
        self.end_pos = end_pos if end_pos else (103.85, 1.27)

        print("=" * 80)
        print("船舶航线规划系统初始化（双栅格版）")
        print("=" * 80)
        print(f"起点: {self.start_pos} | 终点: {self.end_pos}")

        # 检查数据文件
        self._check_data_files()

        # 步骤1：加载气象数据
        print("\n[步骤1] 加载ERA5气象数据...")
        self.data_loader = self._load_weather_data()

        # 步骤2：初始化船舶模型
        print("\n[步骤2] 初始化船舶性能模型...")
        self.ship_model = self._initialize_ship_model()

        # 步骤3：初始化气象影响模型
        print("\n[步骤3] 初始化气象影响模型...")
        self.weather_impact_model = self._initialize_weather_model()

        # 步骤4：加载GEBCO双栅格
        print("\n[步骤4] 加载GEBCO双栅格系统...")
        self.grid_processor = self._load_gebco_dual_grid()

        print("\n" + "=" * 80)
        print("系统初始化完成！")
        print("=" * 80)

    def _check_data_files(self):
        """检查数据文件是否存在"""
        weather_path = Path(self.weather_nc_path)
        wave_path = Path(self.wave_nc_path)

        if not weather_path.exists():
            raise FileNotFoundError(f"气象数据文件不存在: {self.weather_nc_path}")
        if not wave_path.exists():
            raise FileNotFoundError(f"波浪数据文件不存在: {self.wave_nc_path}")

        print(f"✓ 气象数据: {self.weather_nc_path}")
        print(f"✓ 波浪数据: {self.wave_nc_path}")

        npy_exists = self.gebco_npy_path and Path(self.gebco_npy_path).exists()
        tif_exists = self.gebco_tif_path and Path(self.gebco_tif_path).exists()

        if npy_exists:
            print(f"✓ GEBCO栅格: {self.gebco_npy_path}")
        if tif_exists:
            print(f"✓ GEBCO原始: {self.gebco_tif_path}")
        if not npy_exists and not tif_exists:
            print("⚠ 警告: 未找到GEBCO文件，陆地检测将被禁用！")

    def _load_weather_data(self):
        """加载ERA5数据"""
        try:
            data_loader = ERA5DataLoader(self.weather_nc_path, self.wave_nc_path)
            print(f"  ✓ 数据时间步数: {data_loader.n_times} 小时")
            return data_loader
        except Exception as e:
            print(f"  ✗ 数据加载失败: {e}")
            raise

    def _initialize_ship_model(self):
        """初始化船舶模型"""
        try:
            ship_params = ShipParameters()
            ship_model = ShipPerformanceModel(ship_params)
            print(f"  ✓ 船型: 15,000 TEU集装箱船")
            print(f"  ✓ 主尺度: L={ship_params.LOA}m, B={ship_params.B}m, T={ship_params.T}m")
            print(f"  ✓ 设计航速: {ship_params.V_design} 节")
            return ship_model
        except Exception as e:
            print(f"  ✗ 船舶模型初始化失败: {e}")
            raise

    def _initialize_weather_model(self):
        """初始化气象影响模型"""
        try:
            weather_model = WeatherImpactModel(
                performance_model=self.ship_model,
                data_loader=self.data_loader
            )
            print("  ✓ 风阻模型: 基于投影面积")
            print("  ✓ 波浪增阻: Townsin简化公式")
            return weather_model
        except Exception as e:
            print(f"  ✗ 气象模型初始化失败: {e}")
            raise

    def _load_gebco_dual_grid(self):
        """加载GEBCO双栅格系统"""
        try:
            processor = GEBCOProcessorLayered(
                npy_file=self.gebco_npy_path,
                tif_file=self.gebco_tif_path,
                ship_draft=16.0,
                port_ukc=2.0,
                port_radius_km=50,
                buffer_km=2,
                land_buffer_km=1,
                auto_rebuild=True
            )

            print("\n  双栅格状态:")
            print(f"    grid_map (优化用): {processor.grid_map.shape}, "
                  f"障碍 {np.sum(processor.grid_map):,} 像元")
            print(f"    land_only_map (可视化用): {processor.land_only_map.shape}, "
                  f"障碍 {np.sum(processor.land_only_map):,} 像元")

            start_nav = processor.is_navigable(self.start_pos[0], self.start_pos[1])
            end_nav = processor.is_navigable(self.end_pos[0], self.end_pos[1])
            print(f"\n  起点可航行: {'✓' if start_nav else '✗'}")
            print(f"  终点可航行: {'✓' if end_nav else '✗'}")

            if not start_nav or not end_nav:
                print("  ⚠ 警告: 起点或终点不可航行，请检查坐标或增大port_radius_km")

            return processor

        except FileNotFoundError as e:
            print(f"  ⚠ GEBCO文件未找到: {e}")
            print("  将在无陆地检测的情况下运行（危险！）")
            return None
        except Exception as e:
            print(f"  ✗ GEBCO加载失败: {e}")
            print("  将在无陆地检测的情况下运行")
            return None

    # ================================================================
    #  单次优化实验
    # ================================================================
    def run_single_optimization(self, start_time_idx: int = 0,
                                algorithm: str = 'INSGA-II',
                                show_collision_check: bool = True):

        print(f"\n{'=' * 80}")
        print(f"运行单次优化实验 - {algorithm}")
        print(f"{'=' * 80}")

        problem = RouteProblem(
            start_pos=self.start_pos,
            end_pos=self.end_pos,
            weather_model=self.weather_impact_model,
            ship_model=self.ship_model,
            start_time_idx=start_time_idx,
            grid_processor=self.grid_processor
        )

        if algorithm == 'INSGA-II':
            optimizer = INSGA_II(problem, config)
        elif algorithm == 'NSGA-II':
            optimizer = StandardNSGAII(problem, config)
        elif algorithm == 'MOEA/D':
            optimizer = MOEAD(problem, config)
        elif algorithm == 'SPEA2':
            optimizer = SPEA2(problem, config)
        elif algorithm == 'MOPSO':
            optimizer = MOPSO(problem, config)
        else:
            print(f"未知算法: {algorithm}，使用INSGA-II")
            optimizer = INSGA_II(problem, config)

        history = optimizer.evolve()

        print(f"\n优化完成！")
        print(f"Pareto前沿规模: {len(optimizer.best_solutions)}")

        if optimizer.best_solutions:
            self._plot_optimization_results(optimizer, history, show_collision_check)

        return optimizer, history

    def _plot_optimization_results(self, optimizer, history, show_collision_check: bool = True):
        """绘制优化结果（使用ResultPlotter）"""
        plotter = ResultPlotter(optimizer, history, self.grid_processor)

        plotter.plot_pareto_front(save_path='pareto_front.png')
        plotter.plot_convergence(save_path='convergence.png')
        plotter.plot_best_solution_info(save_path='best_solution_info.png')

        if self.grid_processor:
            plotter.plot_route_on_grid(
                route_idx=0,
                save_path='best_route_land_only.png',
                show_land_only=True
            )

            plotter.plot_multiple_routes_on_grid(
                n_routes=5,
                save_path='multi_routes_comparison.png',
                show_land_only=True
            )

            if hasattr(self.grid_processor, 'plot_dual_comparison'):
                best_sol = min(optimizer.best_solutions, key=lambda x: x.objectives[0])
                self.grid_processor.plot_dual_comparison(
                    route_positions=best_sol.route_info['positions'],
                    save_path='dual_grid_comparison.png'
                )

    # ================================================================
    #  多算法对比实验（增强版）
    # ================================================================
    def run_algorithm_comparison(self, start_time_idx: int = 0, n_runs: int = 1,
                                 algorithms: list = None):
        """
        运行多算法对比实验（增强版 - CDP统一版）

        Parameters
        ----------
        start_time_idx : int
            起始时间索引
        n_runs : int
            独立运行次数（论文建议≥5次）
        algorithms : list
            参与对比的算法列表，默认全部5种
        """
        if algorithms is None:
            algorithms = ['INSGA-II', 'NSGA-II', 'MOEA/D', 'SPEA2', 'MOPSO']

        print(f"\n{'=' * 80}")
        print(f"多算法对比实验（{len(algorithms)}种算法 - CDP统一版）")
        print(f"参与算法: {', '.join(algorithms)}")
        print(f"独立运行次数: {n_runs}")
        print(f"{'=' * 80}")

        problem = RouteProblem(
            start_pos=self.start_pos,
            end_pos=self.end_pos,
            weather_model=self.weather_impact_model,
            ship_model=self.ship_model,
            start_time_idx=start_time_idx,
            grid_processor=self.grid_processor
        )

        # 调用多算法对比接口（CDP统一版）
        all_results = AlgorithmComparison.run_comparison(
            problem, config, n_runs=n_runs, algorithms=algorithms
        )

        # 绘制多算法对比图表
        AlgorithmComparison.plot_multi_comparison(
            all_results,
            save_path='multi_algorithm_comparison.png'
        )

        # 打印统计汇总（论文用）
        AlgorithmComparison.print_statistical_summary(all_results)

        return all_results

    # ================================================================
    #  完整航程规划（滚动时域）
    # ================================================================
    def run_full_voyage_planning(self, decision_strategy: str = 'balanced',
                                 show_collision_check: bool = True,
                                 start_time_idx: int = 0):
        """运行完整航程规划（滚动时域）"""
        print(f"\n{'=' * 80}")
        print(f"完整航程滚动时域规划 - 策略: {decision_strategy}, 出发时刻: t={start_time_idx}h")
        print(f"{'=' * 80}")

        optimizer = DynamicRouteOptimizer(
            weather_model=self.weather_impact_model,
            ship_model=self.ship_model,
            start_pos=self.start_pos,
            end_pos=self.end_pos,
            start_time_idx=start_time_idx,
            planning_horizon=24,
            execution_step=1,
            grid_processor=self.grid_processor
        )

        results = optimizer.rolling_horizon_planning(
            max_iterations=200,
            decision_strategy=decision_strategy,
            verbose=True
        )

        print("\n生成可视化图表...")
        self._plot_voyage_results(results, decision_strategy, show_collision_check,
                                  start_time_idx=start_time_idx)

        return results

    def _plot_voyage_results(self, results: dict, strategy: str,
                             show_collision_check: bool = True,
                             start_time_idx: int = 0):
        """绘制航程规划结果"""
        positions = results['trajectory']['positions']
        suffix = f"{strategy}_t{start_time_idx}"

        # 1. 轨迹图
        RouteVisualizer.plot_trajectory(
            results,
            weather_model=self.weather_impact_model,
            save_path=f'voyage_trajectory_{suffix}.png'
        )

        # 2. 栅格上的航线
        if self.grid_processor:
            self.grid_processor.plot_grid(
                route_positions=positions,
                save_path=f'voyage_clean_{suffix}.png',
                show_land_only=True,
                clean_mode=True,
                figsize=(20, 16)
            )

            collision_info = self.grid_processor.check_route_collision(positions)
            collision_status = "无碰撞" if collision_info['valid'] else \
                f"碰撞段: {len(collision_info['collision_segments'])}"

            self.grid_processor.plot_grid(
                route_positions=positions,
                title=f'完整航程 ({strategy}, t={start_time_idx}h) - 仅陆地障碍\n{collision_status}',
                save_path=f'voyage_land_only_{suffix}.png',
                show_land_only=True,
                show_collision_check=show_collision_check
            )

            if hasattr(self.grid_processor, 'plot_dual_comparison'):
                self.grid_processor.plot_dual_comparison(
                    route_positions=positions,
                    save_path=f'voyage_dual_comparison_{suffix}.png'
                )

        # 3. 气象叠加图
        RouteVisualizer.plot_weather_overlay(
            results,
            weather_model=self.weather_impact_model,
            time_idx=start_time_idx,
            save_path=f'weather_overlay_{suffix}.png'
        )

    # ================================================================
    #  出发时刻敏感性分析（对应论文第5章5.5.2节）
    # ================================================================
    def departure_time_analysis(self, departure_hours: list = None,
                                decision_strategy: str = 'balanced'):
        """
        出发时刻对航线优化结果的影响分析

        在同一航线、同一决策策略下，测试不同出发时刻（start_time_idx）
        对航行成本、时间、燃油消耗等指标的影响。

        Parameters
        ----------
        departure_hours : list
            出发时刻列表（小时索引），默认按天间隔取样
            数据覆盖16天×24h = 384小时，可用范围 [0, ~360]
        decision_strategy : str
            决策策略: 'balanced', 'cost_priority', 'time_priority'
        """
        if departure_hours is None:
            # 默认：每隔2天取一个出发时刻（共8个场景）
            # 数据范围 0~383h，预留航行时间，最大出发时刻不宜超过 ~300h
            departure_hours = [0, 48, 96, 144, 192, 240]

        print(f"\n{'=' * 80}")
        print(f"出发时刻敏感性分析（论文5.5.2节）")
        print(f"决策策略: {decision_strategy}")
        print(f"测试出发时刻: {departure_hours} (小时索引)")
        print(f"数据总时长: {self.data_loader.n_times}h (约{self.data_loader.n_times // 24}天)")
        print(f"{'=' * 80}")

        # 验证出发时刻不超过数据范围（预留至少48h航行时间）
        max_allowed = self.data_loader.n_times - 48
        valid_hours = [h for h in departure_hours if h <= max_allowed]
        if len(valid_hours) < len(departure_hours):
            skipped = set(departure_hours) - set(valid_hours)
            print(f"  ⚠ 以下出发时刻超出数据范围(最大{max_allowed}h)，已跳过: {skipped}")
        departure_hours = valid_hours

        all_results = []

        for i, t_start in enumerate(departure_hours):
            day = t_start // 24 + 1
            hour = t_start % 24
            scenario_name = f'第{day}天 {hour:02d}:00 出发 (t={t_start}h)'
            print(f"\n场景 {i + 1}/{len(departure_hours)}: {scenario_name}")

            optimizer = DynamicRouteOptimizer(
                weather_model=self.weather_impact_model,
                ship_model=self.ship_model,
                start_pos=self.start_pos,
                end_pos=self.end_pos,
                start_time_idx=t_start,
                planning_horizon=24,
                execution_step=1,
                grid_processor=self.grid_processor
            )

            results = optimizer.rolling_horizon_planning(
                max_iterations=200,
                decision_strategy=decision_strategy,
                verbose=False
            )

            all_results.append({
                'scenario': scenario_name,
                'start_time_idx': t_start,
                'day': day,
                'hour': hour,
                'results': results
            })

            # 打印单次结果摘要
            print(f"  → 总成本: ${results['total_cost']:,.0f} | "
                  f"总时间: {results['total_time']:.1f}h | "
                  f"燃油: {results['total_fuel'] / 1000:.1f}t")

        # 绘制对比图表
        self._plot_departure_time_results(all_results, decision_strategy)
        return all_results

    def _plot_departure_time_results(self, all_results: list, strategy: str):
        """绘制出发时刻敏感性分析结果"""
        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        fig.suptitle(f'出发时刻对航线优化结果的影响分析\n（策略: {strategy}）',
                     fontsize=16, fontweight='bold', y=0.98)

        scenarios = [r['scenario'] for r in all_results]
        # 使用更简短的标签
        x_labels = [f"Day{r['day']}\n{r['hour']:02d}:00" for r in all_results]
        x_pos = np.arange(len(all_results))

        colors = plt.cm.Set2(np.linspace(0, 1, len(all_results)))

        # 1. 总成本对比
        ax = axes[0, 0]
        costs = [r['results']['total_cost'] for r in all_results]
        bars = ax.bar(x_pos, costs, alpha=0.85, color=colors, edgecolor='gray', linewidth=0.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_ylabel('总成本 (USD)', fontsize=12)
        ax.set_title('(a) 不同出发时刻的总成本', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        for bar, cost in zip(bars, costs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'${cost:,.0f}', ha='center', va='bottom', fontsize=8, rotation=0)

        # 2. 总时间对比
        ax = axes[0, 1]
        times = [r['results']['total_time'] for r in all_results]
        bars = ax.bar(x_pos, times, alpha=0.85, color=colors, edgecolor='gray', linewidth=0.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_ylabel('总时间 (小时)', fontsize=12)
        ax.set_title('(b) 不同出发时刻的航行时间', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        for bar, t in zip(bars, times):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{t:.1f}h', ha='center', va='bottom', fontsize=8)

        # 3. 燃油消耗对比
        ax = axes[1, 0]
        fuels = [r['results']['total_fuel'] / 1000 for r in all_results]
        bars = ax.bar(x_pos, fuels, alpha=0.85, color=colors, edgecolor='gray', linewidth=0.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_ylabel('燃油消耗 (吨)', fontsize=12)
        ax.set_title('(c) 不同出发时刻的燃油消耗', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        for bar, f in zip(bars, fuels):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{f:.1f}t', ha='center', va='bottom', fontsize=8)

        # 4. 平均航速对比
        ax = axes[1, 1]
        avg_speeds = []
        for r in all_results:
            if r['results']['total_time'] > 0:
                avg_speeds.append(r['results']['total_distance'] / r['results']['total_time'])
            else:
                avg_speeds.append(0)

        bars = ax.bar(x_pos, avg_speeds, alpha=0.85, color=colors, edgecolor='gray', linewidth=0.5)
        ax.axhline(y=19, color='r', linestyle='--', linewidth=1.5, label='设计航速 (19kn)')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_ylabel('平均航速 (节)', fontsize=12)
        ax.set_title('(d) 不同出发时刻的平均航速', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        for bar, s in zip(bars, avg_speeds):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{s:.1f}kn', ha='center', va='bottom', fontsize=8)

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        save_path = f'departure_time_analysis_{strategy}.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ 出发时刻分析图已保存: {save_path}")
        plt.show()

        # 打印数值汇总表
        self._print_departure_time_summary(all_results, strategy)

    def _print_departure_time_summary(self, all_results: list, strategy: str):
        """打印出发时刻敏感性分析的数值汇总表"""
        print("\n" + "=" * 100)
        print(f"出发时刻敏感性分析汇总表（策略: {strategy}）")
        print("=" * 100)

        header = (f"{'出发时刻':<22} | {'总成本(USD)':>14} | {'总时间(h)':>10} | "
                  f"{'燃油(t)':>10} | {'平均航速(kn)':>12} | {'总距离(nm)':>12}")
        print(header)
        print("-" * 100)

        costs, times, fuels = [], [], []

        for r in all_results:
            res = r['results']
            cost = res['total_cost']
            time = res['total_time']
            fuel = res['total_fuel'] / 1000
            dist = res['total_distance']
            speed = dist / time if time > 0 else 0

            costs.append(cost)
            times.append(time)
            fuels.append(fuel)

            print(f"{r['scenario']:<22} | ${cost:>13,.0f} | {time:>9.1f}h | "
                  f"{fuel:>9.1f}t | {speed:>11.1f}kn | {dist:>11.1f}nm")

        print("-" * 100)

        # 统计信息
        print(f"{'最小值':<22} | ${min(costs):>13,.0f} | {min(times):>9.1f}h | "
              f"{min(fuels):>9.1f}t |")
        print(f"{'最大值':<22} | ${max(costs):>13,.0f} | {max(times):>9.1f}h | "
              f"{max(fuels):>9.1f}t |")
        print(f"{'均值':<22} | ${np.mean(costs):>13,.0f} | {np.mean(times):>9.1f}h | "
              f"{np.mean(fuels):>9.1f}t |")

        if max(costs) > 0:
            cost_var = (max(costs) - min(costs)) / np.mean(costs) * 100
            time_var = (max(times) - min(times)) / np.mean(times) * 100
            fuel_var = (max(fuels) - min(fuels)) / np.mean(fuels) * 100
            print(f"{'波动幅度':<22} | {cost_var:>13.1f}% | {time_var:>9.1f}% | "
                  f"{fuel_var:>9.1f}% |")

        print("=" * 100)

    # ================================================================
    #  旧版敏感性分析（保留兼容性，内部调用出发时刻分析）
    # ================================================================
    def sensitivity_analysis(self, scenarios: list):
        """敏感性分析（兼容旧接口，内部转为出发时刻分析）"""
        print(f"\n{'=' * 80}")
        print("敏感性分析（出发时刻对比）")
        print(f"{'=' * 80}")

        departure_hours = [s['start_time_idx'] for s in scenarios]
        return self.departure_time_analysis(
            departure_hours=departure_hours,
            decision_strategy='balanced'
        )

    # ================================================================
    #  保存GEBCO栅格
    # ================================================================
    def save_gebco_grid(self, output_path: str = None):
        """保存GEBCO双栅格"""
        if self.grid_processor is None:
            print("无GEBCO数据可保存")
            return

        if output_path is None:
            output_path = "shanghai_singapore_grid.npy"

        self.grid_processor.save_grid(output_path)


# ==================== 主函数 ====================
def main():
    """主函数"""

    # ==================== 数据文件路径配置 ====================
    WEATHER_NC = "data_stream-oper_stepType-instant.nc"
    WAVE_NC = "data_stream-wave_stepType-instant.nc"

    GEBCO_NPY = "shanghai_singapore_grid.npy"
    GEBCO_TIF = "gebco_2025.tif"

    # ==================== 选择测试航线 ====================
    print("\n" + "=" * 80)
    print("船舶航线优化系统 - 双栅格版")
    print("=" * 80)
    print("\n请选择测试航线:")
    for key, route in TEST_ROUTES.items():
        print(f"  {key}. {route['name']} ({route['distance_nm']} 海里)")

    route_choice = input("\n请输入航线编号 (1-5，默认1): ").strip() or '1'

    if route_choice in TEST_ROUTES:
        selected_route = TEST_ROUTES[route_choice]
        START_POS = selected_route['start']
        END_POS = selected_route['end']
        print(f"\n✓ 已选择: {selected_route['name']}")
        print(f"  起点: {START_POS}")
        print(f"  终点: {END_POS}")
    else:
        print("\n无效选择，使用默认航线（上海→宁波）")
        START_POS = (121.5, 31.2)
        END_POS = (121.8, 29.9)

    # ==================== 初始化系统 ====================
    try:
        pipeline = ShipRouteOptimizationPipeline(
            WEATHER_NC,
            WAVE_NC,
            gebco_npy_path=GEBCO_NPY,
            gebco_tif_path=GEBCO_TIF,
            start_pos=START_POS,
            end_pos=END_POS
        )
    except FileNotFoundError as e:
        print(f"\n错误: {e}")
        print("请确保数据文件存在于当前目录")
        return

    # ==================== 选择运行模式 ====================
    print("\n请选择运行模式:")
    print("  1. 单次优化实验 (快速测试INSGA-II)")
    print("  2. 多算法对比实验 (INSGA-II / NSGA-II / MOEA/D / SPEA2 / MOPSO)")
    print("  3. 完整航程规划 (滚动时域)")
    print("  4. 出发时刻敏感性分析 (不同出发时间对比)")
    print("  5. 运行全部实验")
    print("  6. 仅保存/更新GEBCO双栅格")

    choice = input("\n请输入选项 (1-6): ").strip()

    if choice == '1':
        # 单次优化
        optimizer, history = pipeline.run_single_optimization(
            start_time_idx=0,
            algorithm='INSGA-II',
            show_collision_check=True
        )

    elif choice == '2':
        # 多算法对比
        print("\n请选择对比模式:")
        print("  1. 全部5种算法对比（推荐，耗时较长）")
        print("  2. 仅INSGA-II vs NSGA-II（快速）")
        print("  3. INSGA-II vs MOEA/D vs SPEA2（进化算法对比）")
        print("  4. 自定义选择")

        comp_choice = input("请输入选项 (1-4，默认1): ").strip() or '1'

        if comp_choice == '1':
            algorithms = ['INSGA-II', 'NSGA-II', 'MOEA/D', 'SPEA2', 'MOPSO']
        elif comp_choice == '2':
            algorithms = ['INSGA-II', 'NSGA-II']
        elif comp_choice == '3':
            algorithms = ['INSGA-II', 'MOEA/D', 'SPEA2']
        else:
            print("\n可选算法: INSGA-II, NSGA-II, MOEA/D, SPEA2, MOPSO")
            alg_input = input("请输入算法名称（逗号分隔）: ").strip()
            algorithms = [a.strip() for a in alg_input.split(',')]
            valid_algs = ['INSGA-II', 'NSGA-II', 'MOEA/D', 'SPEA2', 'MOPSO']
            algorithms = [a for a in algorithms if a in valid_algs]
            if not algorithms:
                print("未选择有效算法，使用默认全部5种")
                algorithms = valid_algs

        run_input = input("独立运行次数 (默认3，论文建议≥5): ").strip() or '3'
        n_runs = int(run_input)

        pipeline.run_algorithm_comparison(
            start_time_idx=0,
            n_runs=n_runs,
            algorithms=algorithms
        )

    elif choice == '3':
        # 完整航程规划
        print("\n请选择决策策略:")
        print("  1. balanced - 平衡方案")
        print("  2. cost_priority - 成本优先")
        print("  3. time_priority - 时间优先")

        strategy_choice = input("请输入选项 (1-3，默认1): ").strip() or '1'
        strategy_map = {'1': 'balanced', '2': 'cost_priority', '3': 'time_priority'}
        strategy = strategy_map.get(strategy_choice, 'balanced')

        pipeline.run_full_voyage_planning(
            decision_strategy=strategy,
            show_collision_check=True,
            start_time_idx=0
        )

    elif choice == '4':
        # ==================== 出发时刻敏感性分析 ====================
        print("\n请选择出发时刻方案:")
        print(f"  数据覆盖范围: {pipeline.data_loader.n_times}h "
              f"(约{pipeline.data_loader.n_times // 24}天)")
        print("  1. 每隔2天出发 (Day1, Day3, Day5, Day7, Day9, Day11)")
        print("  2. 每隔3天出发 (Day1, Day4, Day7, Day10, Day13)")
        print("  3. 前5天每天出发 (Day1~Day5)")
        print("  4. 自定义出发时刻")

        dep_choice = input("请输入选项 (1-4，默认1): ").strip() or '1'

        if dep_choice == '1':
            departure_hours = [0, 48, 96, 144, 192, 240]
        elif dep_choice == '2':
            departure_hours = [0, 72, 144, 216, 288]
        elif dep_choice == '3':
            departure_hours = [0, 24, 48, 72, 96]
        else:
            dep_input = input("请输入出发时刻（小时，逗号分隔，如 0,48,96,144）: ").strip()
            try:
                departure_hours = [int(x.strip()) for x in dep_input.split(',')]
            except ValueError:
                print("输入格式错误，使用默认方案")
                departure_hours = [0, 48, 96, 144, 192, 240]

        print("\n请选择决策策略:")
        print("  1. balanced   2. cost_priority   3. time_priority")
        st_choice = input("请输入选项 (1-3，默认1): ").strip() or '1'
        st_map = {'1': 'balanced', '2': 'cost_priority', '3': 'time_priority'}
        strategy = st_map.get(st_choice, 'balanced')

        pipeline.departure_time_analysis(
            departure_hours=departure_hours,
            decision_strategy=strategy
        )

    elif choice == '5':
        # ==================== 运行全部实验 ====================
        print("\n运行完整的论文实验流程...")

        # --- 实验1: 多算法对比（5.2节）---
        print("\n" + "=" * 60)
        print("[实验1] 多算法对比实验（5种算法 × 3次独立运行）")
        print("=" * 60)
        pipeline.run_algorithm_comparison(
            start_time_idx=0,
            n_runs=3,
            algorithms=['INSGA-II', 'NSGA-II', 'MOEA/D', 'SPEA2', 'MOPSO']
        )

        # --- 实验2: 不同决策策略的完整航程规划（5.3-5.4节）---
        print("\n" + "=" * 60)
        print("[实验2] 完整航程规划（三种决策策略）")
        print("=" * 60)
        for strategy in ['balanced', 'cost_priority', 'time_priority']:
            print(f"\n--- 策略: {strategy} ---")
            pipeline.run_full_voyage_planning(
                decision_strategy=strategy,
                show_collision_check=True,
                start_time_idx=0
            )

        # --- 实验3: 出发时刻敏感性分析（5.5.2节）---
        print("\n" + "=" * 60)
        print("[实验3] 出发时刻敏感性分析")
        print("=" * 60)
        pipeline.departure_time_analysis(
            departure_hours=[0, 48, 96],
            decision_strategy='balanced'
        )

        print("\n" + "=" * 60)
        print("所有实验完成！")
        print("=" * 60)

    elif choice == '6':
        output_name = input("输出文件名 (默认 shanghai_singapore_grid.npy): ").strip()
        if not output_name:
            output_name = "shanghai_singapore_grid_v2.npy"
        pipeline.save_gebco_grid(output_name)

    else:
        print("无效选项，退出程序。")

    print("\n" + "=" * 80)
    print("程序执行完毕！")
    print("=" * 80)


if __name__ == "__main__":
    main()