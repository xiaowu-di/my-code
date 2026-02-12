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
from comparison_tools import StandardNSGAII, PerformanceMetrics, AlgorithmComparison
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

        # 检查GEBCO文件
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
            # 使用新的双栅格版本
            processor = GEBCOProcessorLayered(
                npy_file=self.gebco_npy_path,
                tif_file=self.gebco_tif_path,
                ship_draft=16.0,
                port_ukc=2.0,
                port_radius_km=50,
                buffer_km=2,
                land_buffer_km=1,
                auto_rebuild=True  # 旧格式自动重建
            )

            # 验证双栅格
            print("\n  双栅格状态:")
            print(f"    grid_map (优化用): {processor.grid_map.shape}, "
                  f"障碍 {np.sum(processor.grid_map):,} 像元")
            print(f"    land_only_map (可视化用): {processor.land_only_map.shape}, "
                  f"障碍 {np.sum(processor.land_only_map):,} 像元")

            # 验证起终点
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
            grid_processor=self.grid_processor  # 传入双栅格处理器
        )

        if algorithm == 'INSGA-II':
            optimizer = INSGA_II(problem, config)
        else:
            optimizer = StandardNSGAII(problem, config)

        history = optimizer.evolve()

        print(f"\n优化完成！")
        print(f"Pareto前沿规模: {len(optimizer.best_solutions)}")

        # 绘制结果
        if optimizer.best_solutions:
            self._plot_optimization_results(optimizer, history, show_collision_check)

        return optimizer, history

    def _plot_optimization_results(self, optimizer, history, show_collision_check: bool = True):
        """绘制优化结果（使用ResultPlotter）"""

        # 使用新的ResultPlotter类
        plotter = ResultPlotter(optimizer, history, self.grid_processor)

        # 绘制各图表
        plotter.plot_pareto_front(save_path='pareto_front.png')
        plotter.plot_convergence(save_path='convergence.png')
        plotter.plot_best_solution_info(save_path='best_solution_info.png')

        if self.grid_processor:
            # 使用land_only_map可视化（浅水区不显示为障碍）
            plotter.plot_route_on_grid(
                route_idx=0,
                save_path='best_route_land_only.png',
                show_land_only=True
            )

            # 多航线对比
            plotter.plot_multiple_routes_on_grid(
                n_routes=5,
                save_path='multi_routes_comparison.png',
                show_land_only=True
            )

            # 可选：双栅格对比图
            if hasattr(self.grid_processor, 'plot_dual_comparison'):
                best_sol = min(optimizer.best_solutions, key=lambda x: x.objectives[0])
                self.grid_processor.plot_dual_comparison(
                    route_positions=best_sol.route_info['positions'],
                    save_path='dual_grid_comparison.png'
                )

    def run_algorithm_comparison(self, start_time_idx: int = 0, n_runs: int = 1):
        """运行算法对比实验"""
        print(f"\n{'=' * 80}")
        print("INSGA-II vs 标准NSGA-II 对比实验")
        print(f"{'=' * 80}")

        problem = RouteProblem(
            start_pos=self.start_pos,
            end_pos=self.end_pos,
            weather_model=self.weather_impact_model,
            ship_model=self.ship_model,
            start_time_idx=start_time_idx,
            grid_processor=self.grid_processor
        )

        insga_results, nsga_results = AlgorithmComparison.run_comparison(
            problem, config, n_runs=n_runs
        )

        AlgorithmComparison.plot_comparison(
            insga_results, nsga_results,
            save_path='comparison_results.png'
        )

        return insga_results, nsga_results

    def run_full_voyage_planning(self, decision_strategy: str = 'balanced',
                                 show_collision_check: bool = True):
        """运行完整航程规划（滚动时域）"""
        print(f"\n{'=' * 80}")
        print(f"完整航程滚动时域规划 - 策略: {decision_strategy}")
        print(f"{'=' * 80}")

        optimizer = DynamicRouteOptimizer(
            weather_model=self.weather_impact_model,
            ship_model=self.ship_model,
            start_pos=self.start_pos,
            end_pos=self.end_pos,
            start_time_idx=0,
            planning_horizon=24,
            execution_step=1,
            grid_processor=self.grid_processor
        )

        results = optimizer.rolling_horizon_planning(
            max_iterations=200,
            decision_strategy=decision_strategy,
            verbose=True
        )

        # 可视化
        print("\n生成可视化图表...")
        self._plot_voyage_results(results, decision_strategy, show_collision_check)

        return results

    def _plot_voyage_results(self, results: dict, strategy: str,
                             show_collision_check: bool = True):
        """绘制航程规划结果"""

        positions = results['trajectory']['positions']

        # 1. 轨迹图
        RouteVisualizer.plot_trajectory(
            results,
            weather_model=self.weather_impact_model,
            save_path=f'voyage_trajectory_{strategy}.png'
        )

        # 2. 栅格上的航线
        if self.grid_processor:
            # === 新增：纯净版航线图（无任何标注）===
            self.grid_processor.plot_grid(
                route_positions=positions,
                save_path=f'voyage_clean_{strategy}.png',
                show_land_only=True,
                clean_mode=True,  # 关键参数
                figsize=(20, 16)  # 可调整尺寸
            )

            # 原有的带标注版本（可选）
            collision_info = self.grid_processor.check_route_collision(positions)
            collision_status = "无碰撞" if collision_info['valid'] else \
                f"碰撞段: {len(collision_info['collision_segments'])}"

            self.grid_processor.plot_grid(
                route_positions=positions,
                title=f'完整航程 ({strategy}) - 仅陆地障碍\n{collision_status}',
                save_path=f'voyage_land_only_{strategy}.png',
                show_land_only=True,
                show_collision_check=show_collision_check
            )

            # 双栅格对比图
            self.grid_processor.plot_dual_comparison(
                route_positions=positions,
                save_path=f'voyage_dual_comparison_{strategy}.png'
            )

        # 3. 气象叠加图
        RouteVisualizer.plot_weather_overlay(
            results,
            weather_model=self.weather_impact_model,
            time_idx=0,
            save_path=f'weather_overlay_{strategy}.png'
        )

    def sensitivity_analysis(self, scenarios: list):
        """敏感性分析"""
        print(f"\n{'=' * 80}")
        print("敏感性分析")
        print(f"{'=' * 80}")

        all_results = []

        for i, scenario in enumerate(scenarios):
            print(f"\n场景 {i + 1}/{len(scenarios)}: {scenario['name']}")

            optimizer = DynamicRouteOptimizer(
                weather_model=self.weather_impact_model,
                ship_model=self.ship_model,
                start_pos=self.start_pos,
                end_pos=self.end_pos,
                start_time_idx=scenario['start_time_idx'],
                planning_horizon=24,
                execution_step=1,
                grid_processor=self.grid_processor
            )

            results = optimizer.rolling_horizon_planning(
                max_iterations=200,
                decision_strategy='balanced',
                verbose=False
            )

            all_results.append({
                'scenario': scenario['name'],
                'results': results
            })

        self._plot_sensitivity_results(all_results)

        return all_results

    def _plot_sensitivity_results(self, all_results: list):
        """绘制敏感性分析结果"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        scenarios = [r['scenario'] for r in all_results]

        # 1. 总成本
        ax = axes[0, 0]
        costs = [r['results']['total_cost'] for r in all_results]
        bars = ax.bar(scenarios, costs, alpha=0.8, color='steelblue')
        ax.set_ylabel('总成本 (USD)', fontsize=12)
        ax.set_title('不同场景下的总成本', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        # 添加数值标签
        for bar, cost in zip(bars, costs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'${cost:,.0f}', ha='center', va='bottom', fontsize=9)

        # 2. 总时间
        ax = axes[0, 1]
        times = [r['results']['total_time'] for r in all_results]
        bars = ax.bar(scenarios, times, alpha=0.8, color='coral')
        ax.set_ylabel('总时间 (小时)', fontsize=12)
        ax.set_title('不同场景下的航行时间', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 3. 燃油消耗
        ax = axes[1, 0]
        fuels = [r['results']['total_fuel'] / 1000 for r in all_results]
        bars = ax.bar(scenarios, fuels, alpha=0.8, color='green')
        ax.set_ylabel('燃油消耗 (吨)', fontsize=12)
        ax.set_title('不同场景下的燃油消耗', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 4. 平均航速
        ax = axes[1, 1]
        avg_speeds = []
        for r in all_results:
            if r['results']['total_time'] > 0:
                avg_speeds.append(r['results']['total_distance'] / r['results']['total_time'])
            else:
                avg_speeds.append(0)

        bars = ax.bar(scenarios, avg_speeds, alpha=0.8, color='purple')
        ax.axhline(y=19, color='r', linestyle='--', label='设计航速')
        ax.set_ylabel('平均航速 (节)', fontsize=12)
        ax.set_title('不同场景下的平均航速', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        plt.tight_layout()
        plt.savefig('sensitivity_analysis.png', dpi=300, bbox_inches='tight')
        print("\n✓ 敏感性分析图已保存: sensitivity_analysis.png")
        plt.show()

    def save_gebco_grid(self, output_path: str = None):
        """保存GEBCO双栅格（便于下次快速加载）"""
        if self.grid_processor is None:
            print("无GEBCO数据可保存")
            return

        if output_path is None:
            output_path = "shanghai_singapore_grid.npy"

        self.grid_processor.save_grid(output_path)


def main():
    """主函数"""

    # ==================== 数据文件路径配置 ====================
    WEATHER_NC = "data_stream-oper_stepType-instant.nc"
    WAVE_NC = "data_stream-wave_stepType-instant.nc"

    # GEBCO文件（新格式v2优先，旧格式或tif会自动重建）
    GEBCO_NPY = "shanghai_singapore_grid.npy"  # 新格式双栅格
    GEBCO_TIF = "gebco_2025.tif"  # 原始tif（用于重建）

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
    print("  2. 算法对比实验 (INSGA-II vs NSGA-II)")
    print("  3. 完整航程规划 (滚动时域)")
    print("  4. 敏感性分析 (不同气象场景)")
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
        # 算法对比
        pipeline.run_algorithm_comparison(start_time_idx=0, n_runs=3)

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
            show_collision_check=True
        )

    elif choice == '4':
        # 敏感性分析
        scenarios = [
            {'name': '场景1: 秋季常态', 'start_time_idx': 0},
            {'name': '场景2: 台风季', 'start_time_idx': 100},
            {'name': '场景3: 冬季东北风', 'start_time_idx': 200},
        ]
        pipeline.sensitivity_analysis(scenarios)

    elif choice == '5':
        # 运行全部
        print("\n运行完整的论文实验流程...")

        print("\n" + "=" * 60)
        print("[实验1] 算法对比实验")
        print("=" * 60)
        pipeline.run_algorithm_comparison(start_time_idx=0, n_runs=3)

        print("\n" + "=" * 60)
        print("[实验2] 完整航程规划")
        print("=" * 60)
        for strategy in ['balanced', 'cost_priority', 'time_priority']:
            print(f"\n--- 策略: {strategy} ---")
            pipeline.run_full_voyage_planning(
                decision_strategy=strategy,
                show_collision_check=True
            )

        print("\n" + "=" * 60)
        print("[实验3] 敏感性分析")
        print("=" * 60)
        scenarios = [
            {'name': '场景1: 秋季常态', 'start_time_idx': 0},
            {'name': '场景2: 台风季', 'start_time_idx': 100},
            {'name': '场景3: 冬季东北风', 'start_time_idx': 200},
        ]
        pipeline.sensitivity_analysis(scenarios)

        print("\n" + "=" * 60)
        print("所有实验完成！")
        print("=" * 60)

    elif choice == '6':
        # 保存GEBCO栅格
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