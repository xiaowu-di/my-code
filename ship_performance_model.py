import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ShipParameters:
    """船舶参数类 - 存储和管理船舶基本参数"""

    def __init__(self):
        # 已知的基本参数
        self.LOA = 366.0  # 总长 (m)
        self.B = 51.0  # 型宽 (m)
        self.D = 30.0  # 型深 (m)
        self.T = 16.0  # 设计吃水 (m)
        self.TEU = 15128  # 载箱量
        self.DWT = 147996  # 载重吨 (t)
        self.GT = 145000  # 总吨
        self.NT = 68502  # 净吨
        self.V_design = 19.0  # 设计航速 (kn)

        # 主机参数
        self.engine_model = "MAN B&W 11G90ME-C10"

        # 估算的参数
        self.LWL = None  # 水线长 (m)
        self.Cb = None  # 方形系数
        self.Cp = None  # 棱形系数
        self.Cwp = None  # 水线面系数
        self.displacement = None  # 排水量 (t)
        self.S = None  # 湿表面积 (m²)
        self.MCR = None  # 主机最大持续功率 (kW)
        self.SFOC = None  # 燃油消耗率 (g/kWh)
        self.ie = None  # 水线入口半角 (度) - 新增

        # 计算估算参数
        self._estimate_parameters()

    def _estimate_parameters(self):
        """估算缺失的船舶参数"""

        # 1. 水线长估算 (通常为总长的96-98%)
        self.LWL = 0.97 * self.LOA  # 355m

        # 2. 方形系数估算 (基于船型和弗劳德数)
        Fn_design = self.V_design * 0.5144 / np.sqrt(9.81 * self.LWL)
        self.Cb = 0.62 + 0.015 * (0.17 - Fn_design)

        # 3. 排水量估算
        rho = 1.025  # 海水密度 (t/m³)
        self.displacement = self.LWL * self.B * self.T * self.Cb * rho

        # 4. 棱形系数和水线面系数
        self.Cp = 0.98 * self.Cb
        self.Cwp = 0.75 + 0.15 * self.Cb

        # 5. 湿表面积估算 (Mumford公式)
        self.S = 1.7 * self.LWL * self.T + self.displacement / (2 * self.T)

        # 6. 主机功率估算
        self.MCR = 11 * 6240  # 68,640 kW

        # 7. 燃油消耗率
        self.SFOC = 172  # g/kWh (在85% MCR时)

        # 8. 水线入口半角估算 (新增)
        # 对于集装箱船，ie通常在10-20度，与方形系数相关
        self.ie = 12 + 5 * (0.7 - self.Cb)  # 约15度

    def get_summary(self):
        """返回参数汇总字典"""
        return {
            '基本参数': {
                '总长 LOA (m)': self.LOA,
                '型宽 B (m)': self.B,
                '型深 D (m)': self.D,
                '设计吃水 T (m)': self.T,
                '水线长 LWL (m)': round(self.LWL, 2),
                '载箱量 (TEU)': self.TEU,
                '载重吨 DWT (t)': self.DWT,
            },
            '型线参数': {
                '方形系数 Cb': round(self.Cb, 4),
                '棱形系数 Cp': round(self.Cp, 4),
                '水线面系数 Cwp': round(self.Cwp, 4),
                '水线入口半角 ie (°)': round(self.ie, 2),
                '排水量 Δ (t)': round(self.displacement, 0),
                '湿表面积 S (m²)': round(self.S, 0),
            },
            '动力参数': {
                '主机型号': self.engine_model,
                '主机功率 MCR (kW)': self.MCR,
                '设计航速 (kn)': self.V_design,
                '燃油消耗率 SFOC (g/kWh)': self.SFOC,
            }
        }

    def print_summary(self):
        """打印参数汇总"""
        summary = self.get_summary()
        print("=" * 60)
        print("船舶参数汇总 (含估算值)".center(60))
        print("=" * 60)
        for category, params in summary.items():
            print(f"\n【{category}】")
            for key, value in params.items():
                if isinstance(value, (int, float)):
                    print(f"  {key:.<40} {value:>15}")
                else:
                    print(f"  {key:.<40} {value:>15}")
        print("=" * 60)


class ShipPerformanceModel:
    """船舶性能模型 - 计算阻力、功率和速度关系"""

    def __init__(self, ship_params):
        """
        初始化性能模型

        Parameters:
        -----------
        ship_params : ShipParameters
            船舶参数对象
        """
        self.ship = ship_params
        self.rho = 1.025  # 海水密度 (t/m³)
        self.nu = 1.19e-6  # 海水运动粘度 (m²/s)
        self.g = 9.81  # 重力加速度 (m/s²)

        # 推进效率参数
        self.eta_h = 0.65  # 船体效率
        self.eta_r = 1.05  # 相对旋转效率
        self.eta_o = 0.68  # 螺旋桨敞水效率
        self.eta_D = self.eta_h * self.eta_r * self.eta_o  # 总推进效率

    def calculate_resistance(self, V_kn):
        """
        使用Holtrop-Mennen方法计算船舶阻力 (修复版)

        Parameters:
        -----------
        V_kn : float or array
            船速 (节)

        Returns:
        --------
        R_total : float or array
            总阻力 (kN)
        components : dict
            阻力分量字典
        """
        # 输入验证
        V_kn = np.atleast_1d(V_kn).astype(float)
        if np.any(V_kn <= 0):
            raise ValueError("船速必须为正数")

        V = V_kn * 0.5144  # 转换为m/s

        # 无量纲参数
        Fn = V / np.sqrt(self.g * self.ship.LWL)
        Rn = V * self.ship.LWL / self.nu

        # 1. 摩擦阻力系数 (ITTC-1957)
        Cf = 0.075 / (np.log10(Rn) - 2) ** 2

        # 2. 形状因子 (1+k1)
        LR = self.ship.LWL / (self.ship.B * self.ship.T) ** 0.5
        k1 = -0.095 + 25.6 * self.ship.Cb / LR
        k1 = max(k1, 0)  # 确保非负

        # 3. 摩擦阻力
        Rf = 0.5 * self.rho * 1000 * self.ship.S * V ** 2 * Cf * (1 + k1) / 1000  # kN

        # 4. 兴波阻力 (修复版 - 使用正确的ie参数)
        ie = self.ship.ie  # 水线入口半角

        # 修正后的c1计算
        c1 = 2223105 * (self.ship.Cb ** 3.78613) * \
             ((self.ship.T / self.ship.B) ** 1.07961) * \
             ((90 - ie) ** (-1.37565))
        c1 = max(c1, 0)

        m1 = 0.0140407 * (self.ship.LWL / self.ship.T) - \
             1.75254 * (self.ship.displacement ** (1 / 3) / self.ship.LWL) - \
             4.79323 * (self.ship.B / self.ship.LWL) - 16.0

        # 兴波阻力计算（修复版 - 处理高速情况）
        Rw = np.zeros_like(Fn)

        # 低速区 (Fn < 0.4)
        low_speed_mask = Fn < 0.4
        if np.any(low_speed_mask):
            Fn_low = np.maximum(Fn[low_speed_mask], 0.1)  # 避免除零
            Rw[low_speed_mask] = c1 * np.exp(m1 * Fn_low ** (-0.9) + \
                                             m1 * np.cos(3.29 / Fn_low ** 2)) * \
                                 self.ship.displacement * self.g / 1000

        # 高速区 (Fn >= 0.4) - 使用高速公式
        high_speed_mask = Fn >= 0.4
        if np.any(high_speed_mask):
            # 高速兴波阻力简化公式
            m4 = 0.4 * np.exp(-0.034 * Fn[high_speed_mask] ** (-3.29))
            Rw[high_speed_mask] = c1 * np.exp(m1 * 0.4 ** (-0.9)) * m4 * \
                                  self.ship.displacement * self.g / 1000

        # 确保非负
        Rw = np.maximum(Rw, 0)

        # 5. 附体阻力 (假设为总阻力的5%)
        Ra = 0.05 * (Rf + Rw)

        # 6. 空气阻力 (简化估算)
        A_T = self.ship.B * 20  # 水上横截面积估计
        Rair = 0.5 * 1.225 * 0.8 * A_T * V ** 2 / 1000  # kN

        # 总阻力
        R_total = Rf + Rw + Ra + Rair

        # 处理标量输入
        if R_total.size == 1:
            R_total = float(R_total)
            Rf = float(Rf)
            Rw = float(Rw)
            Ra = float(Ra)
            Rair = float(Rair)

        components = {
            'friction': Rf,
            'wave': Rw,
            'appendage': Ra,
            'air': Rair,
            'total': R_total
        }

        return R_total, components

    def calculate_power(self, V_kn):
        """
        计算所需有效功率和轴功率

        Parameters:
        -----------
        V_kn : float or array
            船速 (节)

        Returns:
        --------
        PE : float or array
            有效功率 (kW)
        PD : float or array
            轴功率 (kW)
        """
        V = np.atleast_1d(V_kn) * 0.5144  # m/s
        R_total, _ = self.calculate_resistance(V_kn)

        # 有效功率
        PE = R_total * V  # kW

        # 轴功率
        PD = PE / self.eta_D

        # 处理标量输入
        if np.array(PE).size == 1:
            PE = float(PE)
            PD = float(PD)

        return PE, PD

    def calculate_fuel_consumption(self, V_kn, distance_nm):
        """
        计算航行油耗

        Parameters:
        -----------
        V_kn : float
            船速 (节)
        distance_nm : float
            航程 (海里)

        Returns:
        --------
        fuel_consumption : float
            燃油消耗 (吨)
        time_hours : float
            航行时间 (小时)
        """
        if V_kn <= 0:
            raise ValueError("船速必须为正数")
        if distance_nm < 0:
            raise ValueError("航程不能为负数")

        _, PD = self.calculate_power(V_kn)

        # 主机负荷率
        load_ratio = PD / self.ship.MCR

        if load_ratio > 0.85:
            print(f"警告: 负荷率 {load_ratio:.2%} 超过推荐值85%")

        # 航行时间
        time_hours = distance_nm / V_kn

        # 燃油消耗 (吨)
        fuel_consumption = PD * time_hours * self.ship.SFOC / 1e6

        return fuel_consumption, time_hours

    def get_fuel_rate(self, V_kn):
        """
        获取单位距离燃油消耗率（新增便捷方法）

        Parameters:
        -----------
        V_kn : float
            船速 (节)

        Returns:
        --------
        fuel_rate : float
            燃油消耗率 (kg/nm)
        """
        if V_kn <= 0:
            raise ValueError("船速必须为正数")

        _, PD = self.calculate_power(V_kn)

        # 每小时燃油消耗 (kg/h)
        fuel_per_hour = PD * self.ship.SFOC / 1000

        # 每海里燃油消耗 (kg/nm)
        fuel_rate = fuel_per_hour / V_kn

        return fuel_rate

    def get_fuel_rate_per_hour(self, V_kn):
        """
        获取每小时燃油消耗率

        Parameters:
        -----------
        V_kn : float
            船速 (节)

        Returns:
        --------
        fuel_rate : float
            燃油消耗率 (kg/h)
        """
        if V_kn <= 0:
            raise ValueError("船速必须为正数")

        _, PD = self.calculate_power(V_kn)

        # 每小时燃油消耗 (kg/h)
        fuel_per_hour = PD * self.ship.SFOC / 1000

        return fuel_per_hour

    def get_speed_power_curve(self, V_range=None):
        """
        生成速度-功率曲线数据

        Parameters:
        -----------
        V_range : array-like, optional
            速度范围 (节)，默认10-24节

        Returns:
        --------
        df : pandas.DataFrame
            包含速度、阻力、功率等数据的表格
        """
        if V_range is None:
            V_range = np.linspace(10, 24, 50)

        results = []
        for V in V_range:
            R_total, components = self.calculate_resistance(V)
            PE, PD = self.calculate_power(V)
            fuel_rate = self.get_fuel_rate(V)

            results.append({
                '船速(kn)': V,
                '总阻力(kN)': R_total,
                '摩擦阻力(kN)': components['friction'],
                '兴波阻力(kN)': components['wave'],
                '有效功率(kW)': PE,
                '轴功率(kW)': PD,
                '负荷率(%)': PD / self.ship.MCR * 100,
                '燃油率(kg/nm)': fuel_rate
            })

        return pd.DataFrame(results)

    def plot_performance_curves(self, save_path=None):
        """绘制船舶性能曲线"""
        df = self.get_speed_power_curve()

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('船舶性能曲线分析', fontsize=16, fontweight='bold')

        # 1. 阻力曲线
        ax1 = axes[0, 0]
        ax1.plot(df['船速(kn)'], df['总阻力(kN)'], 'b-', linewidth=2, label='总阻力')
        ax1.plot(df['船速(kn)'], df['摩擦阻力(kN)'], 'g--', label='摩擦阻力')
        ax1.plot(df['船速(kn)'], df['兴波阻力(kN)'], 'r--', label='兴波阻力')
        ax1.axvline(self.ship.V_design, color='orange', linestyle=':',
                    label=f'设计航速 {self.ship.V_design} kn')
        ax1.set_xlabel('船速 (节)', fontsize=12)
        ax1.set_ylabel('阻力 (kN)', fontsize=12)
        ax1.set_title('(a) 阻力 vs 船速', fontsize=13)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 功率曲线
        ax2 = axes[0, 1]
        ax2.plot(df['船速(kn)'], df['轴功率(kW)'] / 1000, 'b-', linewidth=2, label='轴功率')
        ax2.axhline(self.ship.MCR / 1000, color='r', linestyle='--',
                    label=f'MCR {self.ship.MCR / 1000:.0f} MW')
        ax2.axhline(0.85 * self.ship.MCR / 1000, color='orange', linestyle=':',
                    label='85% MCR (推荐上限)')
        ax2.axvline(self.ship.V_design, color='green', linestyle=':',
                    label=f'设计航速 {self.ship.V_design} kn')
        ax2.set_xlabel('船速 (节)', fontsize=12)
        ax2.set_ylabel('功率 (MW)', fontsize=12)
        ax2.set_title('(b) 功率 vs 船速', fontsize=13)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 燃油消耗率
        ax3 = axes[1, 0]
        ax3.plot(df['船速(kn)'], df['燃油率(kg/nm)'], 'b-', linewidth=2)
        ax3.axvline(self.ship.V_design, color='orange', linestyle=':',
                    label=f'设计航速 {self.ship.V_design} kn')
        ax3.set_xlabel('船速 (节)', fontsize=12)
        ax3.set_ylabel('燃油消耗 (kg/海里)', fontsize=12)
        ax3.set_title('(c) 单位航程燃油消耗', fontsize=13)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 主机负荷率
        ax4 = axes[1, 1]
        ax4.plot(df['船速(kn)'], df['负荷率(%)'], 'b-', linewidth=2)
        ax4.axhline(85, color='orange', linestyle='--', label='推荐上限 85%')
        ax4.axhline(100, color='r', linestyle='--', label='MCR 100%')
        ax4.axvline(self.ship.V_design, color='green', linestyle=':',
                    label=f'设计航速 {self.ship.V_design} kn')
        ax4.set_xlabel('船速 (节)', fontsize=12)
        ax4.set_ylabel('主机负荷率 (%)', fontsize=12)
        ax4.set_title('(d) 主机负荷率', fontsize=13)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim([0, 110])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 图片已保存至: {save_path}")

        return fig


# ============ 示例使用代码 ============
if __name__ == "__main__":
    # 1. 创建船舶参数对象
    print("正在估算船舶参数...\n")
    ship = ShipParameters()
    ship.print_summary()

    # 2. 创建性能模型
    print("\n正在建立性能模型...\n")
    model = ShipPerformanceModel(ship)

    # 3. 计算设计航速的性能
    print(f"\n【设计航速 {ship.V_design} kn 的性能】")
    R_total, components = model.calculate_resistance(ship.V_design)
    PE, PD = model.calculate_power(ship.V_design)
    fuel_rate = model.get_fuel_rate(ship.V_design)

    print(f"  总阻力: {R_total:.2f} kN")
    print(f"    - 摩擦阻力: {components['friction']:.2f} kN")
    print(f"    - 兴波阻力: {components['wave']:.2f} kN")
    print(f"  有效功率: {PE:.2f} kW ({PE / 1000:.2f} MW)")
    print(f"  轴功率: {PD:.2f} kW ({PD / 1000:.2f} MW)")
    print(f"  主机负荷率: {PD / ship.MCR * 100:.1f}%")
    print(f"  燃油消耗率: {fuel_rate:.2f} kg/nm")

    # 4. 计算上海-新加坡航线油耗
    distance_shanghai_singapore = 1460
    fuel, time = model.calculate_fuel_consumption(ship.V_design, distance_shanghai_singapore)
    print(f"\n【上海-新加坡航线 ({distance_shanghai_singapore} 海里)】")
    print(f"  航行时间: {time:.1f} 小时 ({time / 24:.2f} 天)")
    print(f"  燃油消耗: {fuel:.2f} 吨")

    # 5. 绘制性能曲线
    print("\n正在绘制性能曲线...")
    fig = model.plot_performance_curves(save_path='performance_curves.png')
    plt.show()

    print("\n✅ 船舶参数估算与性能模型已建立")