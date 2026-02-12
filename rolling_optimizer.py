import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import copy

from insga2_core import INSGA_II, RouteProblem, Individual, config


class DynamicRouteOptimizer:
    """滚动时域航线优化器（修复版 - 气象影响+平滑降速）"""

    def __init__(self,
                 weather_model,
                 ship_model,
                 start_pos: Tuple[float, float],
                 end_pos: Tuple[float, float],
                 start_time_idx: int = 0,
                 planning_horizon: int = 24,
                 execution_step: int = 1,
                 grid_processor=None):

        self.weather_model = weather_model
        self.ship_model = ship_model
        self.start_pos = start_pos
        self.end_pos = end_pos
        self.start_time_idx = start_time_idx
        self.planning_horizon = planning_horizon
        self.execution_step = execution_step
        self.grid_processor = grid_processor

        # 航程记录
        self.trajectory = {
            'positions': [start_pos],
            'times': [start_time_idx],
            'headings': [],
            'speeds': [],
            'fuel_consumption': [],
            'costs': [],
            'weather_conditions': [],
            'collision_avoided': [],
            'weather_penalty': [],  # 新增：记录气象增阻系数
        }

        self.total_fuel = 0.0
        self.total_cost = 0.0
        self.total_time = 0.0

        # 用于平滑航速的历史记录
        self._last_speed = 18.0  # 初始参考航速

    def calculate_distance(self, pos1: Tuple[float, float],
                           pos2: Tuple[float, float]) -> float:
        """计算两点间距离 (海里)"""
        lon1, lat1 = pos1
        lon2, lat2 = pos2
        lat_avg = np.radians((lat1 + lat2) / 2)
        delta_lon = (lon2 - lon1) * 60 * np.cos(lat_avg)
        delta_lat = (lat2 - lat1) * 60
        return np.sqrt(delta_lon ** 2 + delta_lat ** 2)

    def calculate_bearing(self, pos1: Tuple[float, float],
                          pos2: Tuple[float, float]) -> float:
        """计算从 pos1 指向 pos2 的方位角 (0-360度)"""
        lon1, lat1 = np.radians(pos1)
        lon2, lat2 = np.radians(pos2)
        dlon = lon2 - lon1
        y = np.sin(dlon) * np.cos(lat2)
        x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
        bearing = np.degrees(np.arctan2(y, x))
        return (bearing + 360) % 360

    def calculate_next_position(self, current_pos: Tuple[float, float],
                                heading: float, speed: float,
                                duration: float = 1.0) -> Tuple[float, float]:
        """根据航向和航速计算下一位置"""
        segment_distance = speed * duration
        lat_factor = np.cos(np.radians(current_pos[1]))
        delta_lon = segment_distance * np.sin(np.radians(heading)) / (60 * lat_factor)
        delta_lat = segment_distance * np.cos(np.radians(heading)) / 60
        return (current_pos[0] + delta_lon, current_pos[1] + delta_lat)

    def check_segment_safe(self, pos1: Tuple[float, float],
                           pos2: Tuple[float, float]) -> bool:
        """检查航段是否安全（使用线段碰撞检测）"""
        if self.grid_processor is None:
            return True

        return self.grid_processor.is_segment_navigable(
            pos1[0], pos1[1], pos2[0], pos2[1],
            check_interval=config.segment_check_interval
        )

    def find_safe_heading(self, current_pos: Tuple[float, float],
                          original_heading: float,
                          speed: float,
                          max_deviation: float = 60.0,
                          step: float = 5.0) -> Tuple[float, bool]:
        # 先检查原始航向
        next_pos = self.calculate_next_position(current_pos, original_heading, speed)
        if self.check_segment_safe(current_pos, next_pos):
            return original_heading, True

        # 交替搜索左右偏航
        for deviation in np.arange(step, max_deviation + step, step):
            # 尝试右偏
            heading_right = (original_heading + deviation) % 360
            next_pos = self.calculate_next_position(current_pos, heading_right, speed)
            if self.check_segment_safe(current_pos, next_pos):
                return heading_right, True

            # 尝试左偏
            heading_left = (original_heading - deviation) % 360
            next_pos = self.calculate_next_position(current_pos, heading_left, speed)
            if self.check_segment_safe(current_pos, next_pos):
                return heading_left, True

        return original_heading, False

    def _smooth_speed_transition(self, target_speed: float,
                                 max_change: float = 2.0) -> float:
        speed_diff = target_speed - self._last_speed
        if abs(speed_diff) > max_change:
            # 限制变化幅度
            smoothed_speed = self._last_speed + np.sign(speed_diff) * max_change
        else:
            smoothed_speed = target_speed

        # 确保在合理范围内
        smoothed_speed = np.clip(smoothed_speed, 10.0, 22.0)
        return smoothed_speed

    def _calculate_weather_adjusted_fuel(self, current_pos: Tuple[float, float],
                                         next_pos: Tuple[float, float],
                                         speed: float,
                                         heading: float,
                                         time_idx: int,
                                         duration: float = 1.0) -> Tuple[float, float]:
        # 获取气象数据
        weather_data = self.weather_model.data_loader.get_data_at_point(
            current_pos[0], current_pos[1], time_idx)

        # 基础燃油消耗率 (kg/nm)
        base_fuel_rate = self.ship_model.get_fuel_rate(speed)

        # 计算气象增阻
        wind_speed = weather_data.get('wind_speed', 0)
        wind_dir = weather_data.get('wind_direction', 0)
        wave_height = weather_data.get('wave_height', 0)
        wave_period = weather_data.get('wave_period', 8)  # 默认8秒周期

        # 计算相对风向（船首为0度）
        relative_wind_dir = (wind_dir - heading + 360) % 360

        # 风阻增量系数
        # 顺风(180°)减阻，顶风(0°)增阻
        wind_factor = 1.0
        if wind_speed > 5:  # 风速超过5m/s才考虑
            # 风阻近似公式
            cos_angle = np.cos(np.radians(relative_wind_dir))
            # 顶风时cos=1,顺风时cos=-1
            wind_resistance = 0.5 * 1.225 * wind_speed ** 2 * cos_angle
            # 转换为燃油增量系数（经验公式）
            wind_factor = 1.0 + 0.002 * wind_resistance  # 约每100N增加0.2%燃油
            wind_factor = np.clip(wind_factor, 0.95, 1.25)  # 限制范围

        # 波浪增阻系数
        wave_factor = 1.0
        if wave_height > 0.5:  # 波高超过0.5m才考虑
            # Townsin简化公式的近似
            # 增阻百分比 ≈ 0.64 * H_s^2 / L^0.5 (L为船长)
            # 【修复】使用正确的属性名 self.ship_model.ship 而不是 self.ship_model.params
            ship_length = getattr(self.ship_model.ship, 'LOA', 350)
            wave_resistance_pct = 0.64 * wave_height ** 2 / np.sqrt(ship_length)
            wave_factor = 1.0 + wave_resistance_pct / 100
            wave_factor = np.clip(wave_factor, 1.0, 1.40)  # 限制范围

        # 综合气象惩罚系数
        weather_penalty = wind_factor * wave_factor

        # 计算调整后的燃油消耗
        segment_distance = speed * duration
        adjusted_fuel = base_fuel_rate * segment_distance * weather_penalty

        return adjusted_fuel, weather_penalty

    def select_from_pareto(self, pareto_front: List[Individual],
                           strategy: str = 'balanced') -> Individual:
        """从Pareto前沿选择一个解"""
        if len(pareto_front) == 0:
            return None

        if strategy == 'cost_priority':
            return min(pareto_front, key=lambda x: x.objectives[0])
        elif strategy == 'time_priority':
            return min(pareto_front, key=lambda x: x.objectives[1])
        elif strategy == 'random':
            return np.random.choice(pareto_front)
        else:  # balanced
            costs = np.array([ind.objectives[0] for ind in pareto_front])
            times = np.array([ind.objectives[1] for ind in pareto_front])
            cost_norm = (costs - costs.min()) / (costs.max() - costs.min() + 1e-6)
            time_norm = (times - times.min()) / (times.max() - times.min() + 1e-6)
            distances = np.sqrt(cost_norm ** 2 + time_norm ** 2)
            return pareto_front[np.argmin(distances)]

    def rolling_horizon_planning(self, max_iterations: int = 200,
                                 decision_strategy: str = 'balanced',
                                 verbose: bool = True) -> Dict:
        current_pos = self.start_pos
        current_time_idx = self.start_time_idx
        iteration = 0
        collision_avoidance_count = 0

        print("=" * 80)
        print("开始滚动时域航线规划（修复版 - 气象影响计算）")
        print(f"起点: {self.start_pos}, 终点: {self.end_pos}")
        print(f"优化窗口: {self.planning_horizon}h, 执行步长: {self.execution_step}h")
        if self.grid_processor:
            print(f"✓ 碰撞检测已启用")
        print("✓ 气象影响燃油计算已启用")
        print("✓ 平滑航速过渡已启用")
        print("=" * 80)

        while iteration < max_iterations:
            distance_to_goal = self.calculate_distance(current_pos, self.end_pos)

            if distance_to_goal < 10:
                print(f"\n✓ 已到达目的地！剩余距离: {distance_to_goal:.2f} 海里")
                break

            if current_time_idx + self.planning_horizon >= 384:
                print(f"\n警告: 时间窗口超出气象数据范围，终止规划")
                break

            if verbose:
                print(f"\n{'=' * 80}")
                print(f"迭代 {iteration + 1} | 时刻: {current_time_idx}h | "
                      f"位置: ({current_pos[0]:.2f}°E, {current_pos[1]:.2f}°N)")
                print(f"距终点: {distance_to_goal:.2f} 海里")

            collision_avoided = False

            # ================= 末端接管逻辑（修复：缩小接管距离+平滑降速）=================
            # 【修复】将接管距离从150海里缩小到50海里
            if distance_to_goal < 50.0:
                if verbose:
                    print(f"  >>> [末端接管] 距离小于50海里，切换至直航模式")

                executed_heading = self.calculate_bearing(current_pos, self.end_pos)

                # 【修复】使用平滑过渡，而不是固定18节
                target_speed = min(18.0, self._last_speed)  # 末端适当减速
                executed_speed = self._smooth_speed_transition(target_speed)

                # 检查直航是否安全
                next_pos_test = self.calculate_next_position(
                    current_pos, executed_heading, executed_speed)

                if not self.check_segment_safe(current_pos, next_pos_test):
                    if verbose:
                        print(f"  >>> ⚠ 直航碰撞障碍，尝试规避...")

                    executed_heading, found = self.find_safe_heading(
                        current_pos, executed_heading, executed_speed)

                    if found:
                        collision_avoided = True
                        collision_avoidance_count += 1
                        if verbose:
                            print(f"  >>> ✓ 找到安全航向: {executed_heading:.1f}°")
                    else:
                        # 【修复】渐进式降速，而不是直接跳到12节
                        executed_speed = self._smooth_speed_transition(
                            self._last_speed - 2.0, max_change=2.0)
                        if verbose:
                            print(f"  >>> ⚠ 尝试降速规避: {executed_speed:.1f}kn")

                        # 降速后再检查
                        next_pos_test = self.calculate_next_position(
                            current_pos, executed_heading, executed_speed)
                        if not self.check_segment_safe(current_pos, next_pos_test):
                            # 再次搜索安全航向
                            executed_heading, found = self.find_safe_heading(
                                current_pos, executed_heading, executed_speed,
                                max_deviation=90.0)  # 扩大搜索范围

                if verbose:
                    print(f"  >>> 执行航向: {executed_heading:.1f}°, 航速: {executed_speed:.1f}kn")

            else:
                # ================= 正常优化逻辑 =================
                problem = RouteProblem(
                    start_pos=current_pos,
                    end_pos=self.end_pos,
                    weather_model=self.weather_model,
                    ship_model=self.ship_model,
                    start_time_idx=current_time_idx,
                    grid_processor=self.grid_processor
                )

                optimizer = INSGA_II(problem)
                optimizer.config.max_gen = 100

                if verbose:
                    print(f"运行INSGA-II优化 (种群={optimizer.config.pop_size})...")

                history = optimizer.evolve()

                selected_solution = self.select_from_pareto(
                    optimizer.best_solutions, strategy=decision_strategy)

                if selected_solution is None:
                    print("错误: 未找到可行解，沿直线缓慢前进")
                    executed_heading = self.calculate_bearing(current_pos, self.end_pos)
                    executed_speed = self._smooth_speed_transition(14.0)
                else:
                    if verbose:
                        collision_count = selected_solution.route_info.get('collision_count', 0)
                        print(f"选中方案 - 成本: ${selected_solution.objectives[0]:.2f}, "
                              f"时间: {selected_solution.objectives[1]:.2f}h, "
                              f"碰撞段: {collision_count}")

                    executed_heading = selected_solution.genes[0]
                    raw_speed = selected_solution.route_info['speeds'][0] if \
                        selected_solution.route_info['speeds'] else 17.0

                    # 【修复】应用平滑过渡
                    executed_speed = self._smooth_speed_transition(raw_speed)

                # ========== 执行前二次检查 ==========
                next_pos_test = self.calculate_next_position(
                    current_pos, executed_heading, executed_speed)

                if not self.check_segment_safe(current_pos, next_pos_test):
                    if verbose:
                        print(f"  ⚠ 执行航段碰撞障碍，尝试规避...")

                    executed_heading, found = self.find_safe_heading(
                        current_pos, executed_heading, executed_speed)

                    if found:
                        collision_avoided = True
                        collision_avoidance_count += 1
                        if verbose:
                            print(f"  ✓ 规避成功，新航向: {executed_heading:.1f}°")
                    else:
                        # 【修复】渐进式降速
                        executed_speed = self._smooth_speed_transition(
                            executed_speed - 2.0, max_change=2.0)
                        if verbose:
                            print(f"  ⚠ 降速规避: {executed_speed:.1f}kn")

            # ================= 执行航行 =================
            next_pos = self.calculate_next_position(
                current_pos, executed_heading, executed_speed, self.execution_step)

            # 【修复核心】使用气象调整的燃油计算
            segment_fuel, weather_penalty = self._calculate_weather_adjusted_fuel(
                current_pos=current_pos,
                next_pos=next_pos,
                speed=executed_speed,
                heading=executed_heading,
                time_idx=current_time_idx,
                duration=self.execution_step
            )

            # 成本计算
            fuel_cost = segment_fuel * (config.hfo_price * 0.85 + config.mdo_price * 0.15)
            time_cost = self.execution_step * (config.daily_cost / 24)
            segment_cost = fuel_cost + time_cost

            # 获取气象数据用于记录
            weather_data = self.weather_model.data_loader.get_data_at_point(
                current_pos[0], current_pos[1], current_time_idx)

            # 记录轨迹
            self.trajectory['positions'].append(next_pos)
            self.trajectory['times'].append(current_time_idx + self.execution_step)
            self.trajectory['headings'].append(executed_heading)
            self.trajectory['speeds'].append(executed_speed)
            self.trajectory['fuel_consumption'].append(segment_fuel)
            self.trajectory['costs'].append(segment_cost)
            self.trajectory['weather_conditions'].append(weather_data)
            self.trajectory['collision_avoided'].append(collision_avoided)
            self.trajectory['weather_penalty'].append(weather_penalty)

            # 累计统计
            self.total_fuel += segment_fuel
            self.total_cost += segment_cost
            self.total_time += self.execution_step

            # 【修复】更新历史航速（用于下次平滑）
            self._last_speed = executed_speed

            if verbose:
                avoid_mark = " [规避]" if collision_avoided else ""
                weather_mark = f" [气象系数:{weather_penalty:.2f}]" if weather_penalty > 1.05 else ""
                print(f"执行航段{avoid_mark}{weather_mark} - 航向: {executed_heading:.1f}°, "
                      f"航速: {executed_speed:.2f}kn")
                print(f"累计: 燃油={self.total_fuel:.1f}kg, 成本=${self.total_cost:.2f}, "
                      f"时间={self.total_time:.1f}h")

            current_pos = next_pos
            current_time_idx += self.execution_step
            iteration += 1

        # 汇总结果
        results = {
            'trajectory': self.trajectory,
            'total_fuel': self.total_fuel,
            'total_cost': self.total_cost,
            'total_time': self.total_time,
            'total_distance': sum([s * self.execution_step for s in self.trajectory['speeds']]),
            'iterations': iteration,
            'success': distance_to_goal < 10,
            'collision_avoidance_count': collision_avoidance_count,
            'avg_weather_penalty': np.mean(self.trajectory['weather_penalty']) if self.trajectory[
                'weather_penalty'] else 1.0,
        }

        print("\n" + "=" * 80)
        print("航程规划完成!")
        print(f"总航程: {results['total_distance']:.1f} 海里")
        print(f"总时间: {self.total_time:.1f} 小时 ({self.total_time / 24:.1f} 天)")
        print(f"总燃油: {self.total_fuel:.1f} kg ({self.total_fuel / 1000:.1f} 吨)")
        print(f"总成本: ${self.total_cost:.2f} USD")
        print(f"平均航速: {results['total_distance'] / self.total_time:.2f} 节")
        print(f"平均气象增阻系数: {results['avg_weather_penalty']:.3f}")
        print(f"碰撞规避次数: {collision_avoidance_count}")
        print("=" * 80)

        return results


class RouteVisualizer:
    """航线可视化工具"""

    @staticmethod
    def plot_trajectory(results: Dict, weather_model=None,
                        save_path: Optional[str] = None):
        """绘制航线轨迹（增强版 - 显示气象影响）"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        trajectory = results['trajectory']
        positions = np.array(trajectory['positions'])
        times = np.array(trajectory['times'])

        # 1. 航线轨迹图
        ax = axes[0, 0]
        ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='航线轨迹')

        # 标记规避点
        if 'collision_avoided' in trajectory:
            avoid_indices = [i for i, avoided in enumerate(trajectory['collision_avoided'])
                             if avoided]
            if avoid_indices:
                avoid_pos = positions[np.array(avoid_indices) + 1]
                ax.scatter(avoid_pos[:, 0], avoid_pos[:, 1], c='orange', s=100,
                           marker='^', zorder=5, label=f'规避点({len(avoid_indices)})')

        ax.plot(positions[0, 0], positions[0, 1], 'go', markersize=12, label='起点')
        ax.plot(positions[-1, 0], positions[-1, 1], 'ro', markersize=12, label='终点')
        ax.set_xlabel('经度 (°E)', fontsize=12)
        ax.set_ylabel('纬度 (°N)', fontsize=12)
        ax.set_title('航线轨迹图', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()

        # 2. 航速时间序列
        ax = axes[0, 1]
        if trajectory['speeds']:
            ax.plot(times[:-1], trajectory['speeds'], 'b-', linewidth=2)
            ax.set_xlabel('时间 (小时)', fontsize=12)
            ax.set_ylabel('航速 (节)', fontsize=12)
            ax.set_title('航速变化曲线', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.axhline(y=19, color='r', linestyle='--', label='设计航速')
            ax.set_ylim([10, 22])  # 固定Y轴范围
            ax.legend()

        # 3. 燃油消耗累积
        ax = axes[0, 2]
        if trajectory['fuel_consumption']:
            cumsum_fuel = np.cumsum(trajectory['fuel_consumption'])
            ax.plot(times[:-1], cumsum_fuel, 'g-', linewidth=2)
            ax.set_xlabel('时间 (小时)', fontsize=12)
            ax.set_ylabel('累计燃油消耗 (kg)', fontsize=12)
            ax.set_title('燃油消耗曲线', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)

        # 4. 成本累积
        ax = axes[1, 0]
        if trajectory['costs']:
            cumsum_cost = np.cumsum(trajectory['costs'])
            ax.plot(times[:-1], cumsum_cost, 'r-', linewidth=2)
            ax.set_xlabel('时间 (小时)', fontsize=12)
            ax.set_ylabel('累计成本 (USD)', fontsize=12)
            ax.set_title('运营成本曲线', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)

        # 5. 【新增】气象增阻系数
        ax = axes[1, 1]
        if 'weather_penalty' in trajectory and trajectory['weather_penalty']:
            ax.plot(times[:-1], trajectory['weather_penalty'], 'm-', linewidth=2)
            ax.axhline(y=1.0, color='gray', linestyle='--', label='无增阻')
            ax.set_xlabel('时间 (小时)', fontsize=12)
            ax.set_ylabel('气象增阻系数', fontsize=12)
            ax.set_title('气象影响变化', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend()
            ax.set_ylim([0.9, 1.5])

        # 6. 【新增】每小时燃油消耗
        ax = axes[1, 2]
        if trajectory['fuel_consumption']:
            ax.bar(times[:-1], trajectory['fuel_consumption'], width=0.8, alpha=0.7, color='teal')
            ax.set_xlabel('时间 (小时)', fontsize=12)
            ax.set_ylabel('每小时燃油 (kg)', fontsize=12)
            ax.set_title('逐时燃油消耗', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"航线轨迹图已保存至: {save_path}")

        plt.show()

    @staticmethod
    def plot_weather_overlay(results: Dict, weather_model, time_idx: int = 0,
                             save_path: Optional[str] = None):
        """绘制航线叠加气象场"""
        trajectory = results['trajectory']
        positions = np.array(trajectory['positions'])

        weather_data = weather_model.data_loader.get_data_at_time(time_idx)

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # 1. 风场叠加
        ax = axes[0]
        wind_speed = weather_data['wind_speed']
        im = ax.contourf(weather_model.data_loader.lon,
                         weather_model.data_loader.lat,
                         wind_speed, levels=15, cmap='YlOrRd', alpha=0.7)
        ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=3, label='航线')
        ax.plot(positions[0, 0], positions[0, 1], 'go', markersize=10, label='起点')
        ax.plot(positions[-1, 0], positions[-1, 1], 'ro', markersize=10, label='终点')
        ax.set_xlabel('经度 (°E)', fontsize=12)
        ax.set_ylabel('纬度 (°N)', fontsize=12)
        ax.set_title(f'航线 + 风速场 (时刻={time_idx}h)', fontsize=14, fontweight='bold')
        plt.colorbar(im, ax=ax, label='风速 (m/s)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. 波浪场叠加
        ax = axes[1]
        wave_height = weather_data['wave_height']
        im = ax.contourf(weather_model.data_loader.lon_wave,
                         weather_model.data_loader.lat_wave,
                         wave_height, levels=15, cmap='Blues', alpha=0.7)
        ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=3, label='航线')
        ax.plot(positions[0, 0], positions[0, 1], 'go', markersize=10, label='起点')
        ax.plot(positions[-1, 0], positions[-1, 1], 'ro', markersize=10, label='终点')
        ax.set_xlabel('经度 (°E)', fontsize=12)
        ax.set_ylabel('纬度 (°N)', fontsize=12)
        ax.set_title(f'航线 + 有效波高场 (时刻={time_idx}h)', fontsize=14, fontweight='bold')
        plt.colorbar(im, ax=ax, label='有效波高 (m)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"气象叠加图已保存至: {save_path}")

        plt.show()

    @staticmethod
    def plot_on_grid(results: Dict, grid_processor,
                     save_path: Optional[str] = None,
                     show_land_only: bool = True):
        """在栅格上绘制航线"""
        if grid_processor is None:
            print("无栅格数据")
            return

        positions = results['trajectory']['positions']
        collision_avoidance_count = results.get('collision_avoidance_count', 0)
        avg_penalty = results.get('avg_weather_penalty', 1.0)

        title = (f"滚动时域航线规划结果\n"
                 f"总时间: {results['total_time']:.1f}h, "
                 f"总成本: ${results['total_cost']:,.0f}, "
                 f"规避: {collision_avoidance_count}次, "
                 f"气象系数: {avg_penalty:.2f}")

        grid_processor.plot_grid(
            route_positions=positions,
            title=title,
            save_path=save_path,
            show_land_only=show_land_only,
            show_collision_check=True
        )


# ==================== 使用示例 ====================
if __name__ == "__main__":
    print("滚动时域航线规划器（修复版）已加载")
    print("=" * 60)
    print("修复内容:")
    print("1. ✓ 燃油计算考虑气象影响（风阻+波浪增阻）")
    print("2. ✓ 平滑航速过渡（避免末端突降到12节）")
    print("3. ✓ 末端接管距离从150海里缩小到50海里")
    print("4. ✓ 渐进式降速规避（每次最多降2节）")
    print("5. ✓ 新增气象增阻系数可视化")
    print("6. ✓ 【新增修复】ship_model.ship 属性名称修正")
    print("=" * 60)