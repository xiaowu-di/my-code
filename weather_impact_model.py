import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from functools import lru_cache

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class WeatherImpactModel:
    """
    气象影响模型 - 计算风浪对船速的影响

    [OPT-NEW-02] 新增智能缓存机制
    """

    def __init__(self, performance_model, data_loader=None, enable_cache=True):
        """
        初始化气象影响模型

        Parameters:
        -----------
        performance_model : ShipPerformanceModel
            船舶性能模型对象
        data_loader : ERA5DataLoader, optional
            气象数据加载器
        enable_cache : bool
            [OPT-NEW-02] 是否启用缓存机制（默认True）
        """
        self.perf_model = performance_model
        self.ship = performance_model.ship
        self.data_loader = data_loader

        self.rho_air = 1.225
        self.rho_water = 1025
        self.g = 9.81

        # [OPT-NEW-02] 缓存控制
        self.enable_cache = enable_cache
        self._weather_cache = {}  # 气象数据缓存
        self._resistance_cache = {}  # 阻力计算缓存
        self._speed_loss_cache = {}  # 速度损失缓存

        # 统计信息
        self._cache_hits = {'weather': 0, 'resistance': 0, 'speed_loss': 0}
        self._cache_misses = {'weather': 0, 'resistance': 0, 'speed_loss': 0}

        self._estimate_wind_parameters()
        self._estimate_wave_parameters()

        if self.enable_cache:
            print("  [性能优化] 气象数据缓存已启用")

    def _estimate_wind_parameters(self):
        """估算船舶风阻相关参数（未修改）"""
        freeboard = self.ship.D - self.ship.T
        container_height = 8 * 2.59
        height_above_water = freeboard + container_height

        self.A_F = self.ship.B * height_above_water
        self.A_L = self.ship.LOA * height_above_water
        self.C_F_head = 0.90
        self.C_F_beam = 1.00

        print(f"船舶风阻参数估算:")
        print(f"  水上高度: {height_above_water:.1f} m")
        print(f"  正面投影面积: {self.A_F:.0f} m²")
        print(f"  侧面投影面积: {self.A_L:.0f} m²")

    def _estimate_wave_parameters(self):
        """估算波浪增阻相关参数（未修改）"""
        self.wave_coeff_a = 0.5
        self.wave_coeff_b = 2.0
        self.max_wave_height = 8.0
        self.max_wind_speed = 25.0

        print(f"\n波浪增阻参数:")
        print(f"  增阻系数: a={self.wave_coeff_a}, b={self.wave_coeff_b}")
        print(f"  最大允许波高: {self.max_wave_height} m")
        print(f"  最大允许风速: {self.max_wind_speed} m/s")

    # ============================================================
    # [OPT-NEW-02] 增强缓存机制
    # ============================================================

    def _get_weather_key(self, lat, lon, time_idx):
        """
        [OPT-NEW-02] 生成气象数据缓存键

        使用整数化坐标（精度0.1°）减少浮点误差
        """
        lat_key = round(lat * 10)
        lon_key = round(lon * 10)
        return (lat_key, lon_key, time_idx)

    def get_weather_at_position(self, lat, lon, time_idx):
        """
        获取指定位置和时间的气象条件

        [OPT-NEW-02] 新增缓存机制，避免重复查询
        """
        if self.data_loader is None:
            raise ValueError("未设置data_loader，无法获取气象数据")

        # 缓存查询
        if self.enable_cache:
            cache_key = self._get_weather_key(lat, lon, time_idx)
            if cache_key in self._weather_cache:
                self._cache_hits['weather'] += 1
                return self._weather_cache[cache_key]
            self._cache_misses['weather'] += 1

        # 原始查询
        data = self.data_loader.get_data_at_point(lat, lon, time_idx)

        result = {
            'wind_speed': data['wind_speed'],
            'wind_direction': data['wind_direction'],
            'wave_height': data['wave_height'],
            'wave_direction': data['wave_direction'],
            'wave_period': data['wave_period']
        }

        # 存入缓存
        if self.enable_cache:
            # [OPT-NEW-02] 限制缓存大小，防止内存溢出
            if len(self._weather_cache) > 10000:
                # 清理最老的50%缓存
                keys_to_remove = list(self._weather_cache.keys())[:5000]
                for key in keys_to_remove:
                    del self._weather_cache[key]

            self._weather_cache[cache_key] = result

        return result

    def _get_resistance_key(self, V_kn, wind_speed, wind_dir, wave_height, wave_dir, ship_heading):
        """
        [OPT-NEW-02] 生成阻力计算缓存键

        对浮点数进行四舍五入（精度0.1）
        """
        return (
            round(V_kn * 10),
            round(wind_speed * 10),
            round(wind_dir),
            round(wave_height * 10),
            round(wave_dir),
            round(ship_heading)
        )

    def calculate_wind_resistance(self, wind_speed, wind_direction, ship_heading):
        """
        计算风阻力（未修改算法逻辑）
        """
        relative_wind_angle = (wind_direction - ship_heading) % 360
        if relative_wind_angle > 180:
            relative_wind_angle = 360 - relative_wind_angle

        theta = np.radians(relative_wind_angle)

        C_F = self.C_F_head * np.abs(np.cos(theta)) + \
              self.C_F_beam * np.abs(np.sin(theta))

        A_eff = self.A_F * np.abs(np.cos(theta)) + \
                self.A_L * np.abs(np.sin(theta))

        R_wind = 0.5 * self.rho_air * C_F * A_eff * wind_speed ** 2 / 1000

        return R_wind, relative_wind_angle

    def calculate_wave_resistance(self, wave_height, wave_direction, ship_heading, V_kn):
        """
        计算波浪增阻（未修改算法逻辑）
        """
        relative_wave_angle = (wave_direction - ship_heading) % 360
        if relative_wave_angle > 180:
            relative_wave_angle = 360 - relative_wave_angle

        R_calm, _ = self.perf_model.calculate_resistance(V_kn)

        theta = np.radians(relative_wave_angle)
        direction_factor = 0.5 * (1 + np.cos(theta))

        wave_factor = self.wave_coeff_a * (wave_height ** self.wave_coeff_b)
        R_wave_added = R_calm * wave_factor * direction_factor

        return R_wave_added, relative_wave_angle

    def calculate_total_resistance(self, V_kn, wind_speed, wind_dir,
                                   wave_height, wave_dir, ship_heading):
        """
        计算总阻力

        [OPT-NEW-02] 新增缓存机制
        """
        # 缓存查询
        if self.enable_cache:
            cache_key = self._get_resistance_key(
                V_kn, wind_speed, wind_dir, wave_height, wave_dir, ship_heading
            )
            if cache_key in self._resistance_cache:
                self._cache_hits['resistance'] += 1
                return self._resistance_cache[cache_key]
            self._cache_misses['resistance'] += 1

        # 原始计算
        R_calm, _ = self.perf_model.calculate_resistance(V_kn)

        R_wind, rel_wind_angle = self.calculate_wind_resistance(
            wind_speed, wind_dir, ship_heading
        )

        R_wave_added, rel_wave_angle = self.calculate_wave_resistance(
            wave_height, wave_dir, ship_heading, V_kn
        )

        R_total = R_calm + R_wind + R_wave_added

        result = {
            'R_calm': R_calm,
            'R_wind': R_wind,
            'R_wave_added': R_wave_added,
            'R_total': R_total,
            'relative_wind_angle': rel_wind_angle,
            'relative_wave_angle': rel_wave_angle
        }

        # 存入缓存
        if self.enable_cache:
            if len(self._resistance_cache) > 5000:
                keys_to_remove = list(self._resistance_cache.keys())[:2500]
                for key in keys_to_remove:
                    del self._resistance_cache[key]

            self._resistance_cache[cache_key] = result

        return result

    def calculate_speed_loss(self, V_calm_kn, wind_speed, wind_dir,
                             wave_height, wave_dir, ship_heading,
                             constant_power=True):
        """
        计算气象条件下的速度损失

        [OPT-NEW-02] 新增缓存机制
        算法逻辑完全不变
        """
        # 缓存查询
        if self.enable_cache and constant_power:
            cache_key = (
                round(V_calm_kn * 10),
                round(wind_speed * 10),
                round(wind_dir),
                round(wave_height * 10),
                round(wave_dir),
                round(ship_heading)
            )
            if cache_key in self._speed_loss_cache:
                self._cache_hits['speed_loss'] += 1
                return self._speed_loss_cache[cache_key]
            self._cache_misses['speed_loss'] += 1

        # 原始计算（逻辑完全不变）
        _, P_calm = self.perf_model.calculate_power(V_calm_kn)

        res = self.calculate_total_resistance(
            V_calm_kn, wind_speed, wind_dir,
            wave_height, wave_dir, ship_heading
        )

        if constant_power:
            V_low = 5.0
            V_high = V_calm_kn
            V_weather = V_calm_kn
            eta_D = self.perf_model.eta_D

            for iteration in range(50):
                V_mid = (V_low + V_high) / 2

                res = self.calculate_total_resistance(
                    V_mid, wind_speed, wind_dir,
                    wave_height, wave_dir, ship_heading
                )

                V_ms = V_mid * 0.5144
                P_required = res['R_total'] * V_ms / eta_D

                if abs(P_required - P_calm) < 10:
                    V_weather = V_mid
                    break

                if P_required > P_calm:
                    V_high = V_mid
                else:
                    V_low = V_mid

                V_weather = V_mid

            speed_loss = V_calm_kn - V_weather
            speed_loss_percent = speed_loss / V_calm_kn * 100

        else:
            speed_loss = 0
            speed_loss_percent = 0
            V_weather = V_calm_kn

        result = {
            'V_calm': V_calm_kn,
            'V_weather': V_weather,
            'speed_loss': speed_loss,
            'speed_loss_percent': speed_loss_percent,
            'R_calm': res['R_calm'],
            'R_wind': res['R_wind'],
            'R_wave': res['R_wave_added'],
            'R_total': res['R_total'],
            'power_kW': P_calm
        }

        # 存入缓存
        if self.enable_cache and constant_power:
            if len(self._speed_loss_cache) > 5000:
                keys_to_remove = list(self._speed_loss_cache.keys())[:2500]
                for key in keys_to_remove:
                    del self._speed_loss_cache[key]

            self._speed_loss_cache[cache_key] = result

        return result

    def calculate_speed_and_fuel(self, V_target, lat, lon, time_idx, ship_heading):
        """
        计算实际航速和燃油消耗率

        [OPT-NEW-02] 受益于上游缓存机制
        """
        weather = self.get_weather_at_position(lat, lon, time_idx)

        is_safe, warnings = self.check_weather_safety(
            weather['wind_speed'],
            weather['wave_height']
        )

        result = self.calculate_speed_loss(
            V_calm_kn=V_target,
            wind_speed=weather['wind_speed'],
            wind_dir=weather['wind_direction'],
            wave_height=weather['wave_height'],
            wave_dir=weather['wave_direction'],
            ship_heading=ship_heading
        )

        actual_speed = max(result['V_weather'], 5.0)

        fuel_rate = self.perf_model.get_fuel_rate(actual_speed)

        return actual_speed, fuel_rate, weather, is_safe

    def check_weather_safety(self, wind_speed, wave_height):
        """检查气象条件是否满足安全约束（未修改）"""
        is_safe = True
        warnings_list = []

        if wave_height > self.max_wave_height:
            is_safe = False
            warnings_list.append(
                f"波高 {wave_height:.1f}m 超过安全限值 {self.max_wave_height}m"
            )

        if wind_speed > self.max_wind_speed:
            is_safe = False
            warnings_list.append(
                f"风速 {wind_speed:.1f}m/s 超过安全限值 {self.max_wind_speed}m/s"
            )

        if wave_height > 6.0 and wind_speed > 20.0:
            is_safe = False
            warnings_list.append("恶劣海况：高波浪 + 强风")

        return is_safe, warnings_list

    # ============================================================
    # [OPT-NEW-02] 缓存管理方法
    # ============================================================

    def clear_cache(self):
        """[新增] 清空所有缓存"""
        self._weather_cache.clear()
        self._resistance_cache.clear()
        self._speed_loss_cache.clear()
        self._cache_hits = {'weather': 0, 'resistance': 0, 'speed_loss': 0}
        self._cache_misses = {'weather': 0, 'resistance': 0, 'speed_loss': 0}
        print("✓ 缓存已清空")

    def get_cache_statistics(self):
        """
        [新增] 获取缓存统计信息

        返回：
        - cache_sizes: 各缓存当前大小
        - hit_rates: 各缓存命中率
        """
        total_hits = sum(self._cache_hits.values())
        total_misses = sum(self._cache_misses.values())
        total_requests = total_hits + total_misses

        stats = {
            'cache_sizes': {
                'weather': len(self._weather_cache),
                'resistance': len(self._resistance_cache),
                'speed_loss': len(self._speed_loss_cache)
            },
            'hit_rates': {},
            'total_requests': total_requests,
            'total_hits': total_hits
        }

        for key in ['weather', 'resistance', 'speed_loss']:
            total = self._cache_hits[key] + self._cache_misses[key]
            if total > 0:
                stats['hit_rates'][key] = self._cache_hits[key] / total * 100
            else:
                stats['hit_rates'][key] = 0.0

        return stats

    def print_cache_statistics(self):
        """[新增] 打印缓存统计信息"""
        stats = self.get_cache_statistics()

        print("\n" + "=" * 60)
        print("缓存性能统计:")
        print("=" * 60)
        print(f"缓存大小:")
        print(f"  气象数据: {stats['cache_sizes']['weather']} 条")
        print(f"  阻力计算: {stats['cache_sizes']['resistance']} 条")
        print(f"  速度损失: {stats['cache_sizes']['speed_loss']} 条")
        print(f"\n缓存命中率:")
        print(f"  气象数据: {stats['hit_rates']['weather']:.2f}%")
        print(f"  阻力计算: {stats['hit_rates']['resistance']:.2f}%")
        print(f"  速度损失: {stats['hit_rates']['speed_loss']:.2f}%")
        print(f"\n总请求数: {stats['total_requests']}")
        print(f"总命中数: {stats['total_hits']}")
        if stats['total_requests'] > 0:
            overall_hit_rate = stats['total_hits'] / stats['total_requests'] * 100
            print(f"总命中率: {overall_hit_rate:.2f}%")
        print("=" * 60)

    # ============================================================
    # [保留] 原有分析和绘图方法（未修改）
    # ============================================================

    def analyze_weather_scenario(self, V_calm_kn, wind_speed, wave_height, heading=0):
        """分析不同风浪方向组合下的速度损失（未修改）"""
        angles = np.arange(0, 181, 30)

        results = []
        for angle in angles:
            wind_dir = (heading + angle) % 360
            wave_dir = wind_dir

            res = self.calculate_speed_loss(
                V_calm_kn, wind_speed, wind_dir,
                wave_height, wave_dir, heading
            )

            results.append({
                '相对角度': angle,
                '方向描述': self._angle_to_description(angle),
                '风速(m/s)': wind_speed,
                '波高(m)': wave_height,
                '静水航速(kn)': res['V_calm'],
                '实际航速(kn)': round(res['V_weather'], 2),
                '速度损失(kn)': round(res['speed_loss'], 2),
                '速度损失(%)': round(res['speed_loss_percent'], 1),
                '风阻(kN)': round(res['R_wind'], 1),
                '波浪增阻(kN)': round(res['R_wave'], 1)
            })

        return pd.DataFrame(results)

    def _angle_to_description(self, angle):
        """将角度转换为方向描述（未修改）"""
        if angle < 22.5:
            return "顶风/浪"
        elif angle < 67.5:
            return "偏顶"
        elif angle < 112.5:
            return "横风/浪"
        elif angle < 157.5:
            return "偏顺"
        else:
            return "顺风/浪"

    def plot_speed_loss_analysis(self, V_calm_kn=19.0, save_path=None):
        """绘制速度损失分析图（未修改）"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'气象条件对航速影响分析 (静水航速 {V_calm_kn} kn)',
                     fontsize=16, fontweight='bold')

        # 1. 波高影响
        ax1 = axes[0, 0]
        wave_heights = np.linspace(0, 8, 30)
        speed_loss_list = []

        for H in wave_heights:
            res = self.calculate_speed_loss(
                V_calm_kn, wind_speed=10, wind_dir=0,
                wave_height=H, wave_dir=0, ship_heading=0
            )
            speed_loss_list.append(res['speed_loss'])

        ax1.plot(wave_heights, speed_loss_list, 'b-', linewidth=2)
        ax1.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax1.axvline(self.max_wave_height, color='r', linestyle='--',
                    label=f'安全限值 {self.max_wave_height}m')
        ax1.set_xlabel('有效波高 (m)', fontsize=12)
        ax1.set_ylabel('速度损失 (节)', fontsize=12)
        ax1.set_title('(a) 波高对航速的影响 (顶浪)', fontsize=13)
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # 2. 风速影响
        ax2 = axes[0, 1]
        wind_speeds = np.linspace(0, 30, 30)
        speed_loss_list = []

        for W in wind_speeds:
            res = self.calculate_speed_loss(
                V_calm_kn, wind_speed=W, wind_dir=0,
                wave_height=3, wave_dir=0, ship_heading=0
            )
            speed_loss_list.append(res['speed_loss'])

        ax2.plot(wind_speeds, speed_loss_list, 'g-', linewidth=2)
        ax2.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax2.axvline(self.max_wind_speed, color='r', linestyle='--',
                    label=f'安全限值 {self.max_wind_speed}m/s')
        ax2.set_xlabel('风速 (m/s)', fontsize=12)
        ax2.set_ylabel('速度损失 (节)', fontsize=12)
        ax2.set_title('(b) 风速对航速的影响 (顶风)', fontsize=13)
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        # 3. 方向影响
        ax3 = axes[1, 0]
        angles = np.linspace(0, 180, 30)
        speed_loss_wave = []
        speed_loss_wind = []

        for angle in angles:
            res1 = self.calculate_speed_loss(
                V_calm_kn, wind_speed=0, wind_dir=0,
                wave_height=5, wave_dir=angle, ship_heading=0
            )
            speed_loss_wave.append(res1['speed_loss'])

            res2 = self.calculate_speed_loss(
                V_calm_kn, wind_speed=15, wind_dir=angle,
                wave_height=0, wave_dir=0, ship_heading=0
            )
            speed_loss_wind.append(res2['speed_loss'])

        ax3.plot(angles, speed_loss_wave, 'b-', linewidth=2, label='波浪 (H=5m)')
        ax3.plot(angles, speed_loss_wind, 'g-', linewidth=2, label='风 (W=15m/s)')
        ax3.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax3.set_xlabel('相对角度 (度)', fontsize=12)
        ax3.set_ylabel('速度损失 (节)', fontsize=12)
        ax3.set_title('(c) 风浪方向对航速的影响', fontsize=13)
        ax3.set_xticks([0, 45, 90, 135, 180])
        ax3.set_xticklabels(['顶风/浪', '偏顶', '横风/浪', '偏顺', '顺风/浪'])
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        # 4. 综合影响热力图
        ax4 = axes[1, 1]
        wave_range = np.linspace(0, 8, 20)
        wind_range = np.linspace(0, 25, 20)
        speed_loss_matrix = np.zeros((len(wind_range), len(wave_range)))

        for i, W in enumerate(wind_range):
            for j, H in enumerate(wave_range):
                res = self.calculate_speed_loss(
                    V_calm_kn, wind_speed=W, wind_dir=0,
                    wave_height=H, wave_dir=0, ship_heading=0
                )
                speed_loss_matrix[i, j] = res['speed_loss']

        im = ax4.contourf(wave_range, wind_range, speed_loss_matrix,
                          levels=15, cmap='YlOrRd')
        ax4.contour(wave_range, wind_range, speed_loss_matrix,
                    levels=[1, 2, 3, 4], colors='black', linewidths=0.5)
        ax4.axhline(self.max_wind_speed, color='red', linestyle='--',
                    linewidth=2, label='风速限值')
        ax4.axvline(self.max_wave_height, color='blue', linestyle='--',
                    linewidth=2, label='波高限值')
        cbar = plt.colorbar(im, ax=ax4)
        cbar.set_label('速度损失 (节)', fontsize=11)
        ax4.set_xlabel('有效波高 (m)', fontsize=12)
        ax4.set_ylabel('风速 (m/s)', fontsize=12)
        ax4.set_title('(d) 风浪综合影响 (顶风浪)', fontsize=13)
        ax4.legend(loc='upper left')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 图片已保存至: {save_path}")

        return fig


# ============ 示例使用代码 ============
if __name__ == "__main__":
    print("=" * 70)
    print("气象影响建模模块 (优化版) - 示例运行".center(70))
    print("=" * 70)

    # 需要先导入船舶模型
    from ship_performance_model_optimized import ShipParameters, ShipPerformanceModel

    ship = ShipParameters()
    perf_model = ShipPerformanceModel(ship, enable_lookup_table=True)

    # 创建气象影响模型（启用缓存）
    weather_model = WeatherImpactModel(perf_model, enable_cache=True)

    # 测试速度损失计算（重复计算测试缓存效果）
    print("\n测试速度损失计算（含缓存效果）:")

    # 第一次计算（缓存未命中）
    result1 = weather_model.calculate_speed_loss(
        V_calm_kn=19.0,
        wind_speed=15,
        wind_dir=0,
        wave_height=4.5,
        wave_dir=0,
        ship_heading=180
    )
    print(
        f"  第1次计算: 静水{result1['V_calm']:.2f}kn → 实际{result1['V_weather']:.2f}kn (损失{result1['speed_loss']:.2f}kn)")

    # 第二次相同计算（缓存命中）
    result2 = weather_model.calculate_speed_loss(
        V_calm_kn=19.0,
        wind_speed=15,
        wind_dir=0,
        wave_height=4.5,
        wave_dir=0,
        ship_heading=180
    )
    print(
        f"  第2次计算: 静水{result2['V_calm']:.2f}kn → 实际{result2['V_weather']:.2f}kn (损失{result2['speed_loss']:.2f}kn)")

    # 批量计算测试缓存性能
    print("\n批量计算测试（1000次）...")
    import time

    start_time = time.time()
    for _ in range(1000):
        _ = weather_model.calculate_speed_loss(
            V_calm_kn=19.0,
            wind_speed=15.0,
            wind_dir=0.0,
            wave_height=4.5,
            wave_dir=0.0,
            ship_heading=180.0
        )
    elapsed_time = time.time() - start_time
    print(f"  耗时: {elapsed_time:.3f}秒 ({1000 / elapsed_time:.0f}次/秒)")

    # 打印缓存统计
    weather_model.print_cache_statistics()

    # 绘制分析图
    print("\n正在绘制速度损失分析图...")
    fig = weather_model.plot_speed_loss_analysis(save_path='speed_loss_analysis_optimized.png')
    plt.show()

    # 再次打印缓存统计（绘图后）
    print("\n[绘图后]")
    weather_model.print_cache_statistics()

    print("\n✅ 气象影响建模模块测试完成（优化版）")