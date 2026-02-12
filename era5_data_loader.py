import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime, timedelta

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ERA5DataLoader:
    """ERA5气象数据加载器"""

    def __init__(self, file_instant, file_wave):
        """
        初始化数据加载器 - 自动加载数据并计算风速风向

        Parameters:
        -----------
        file_instant : str
            瞬时气象数据文件路径 (包含u10, v10, t2m)
        file_wave : str
            波浪数据文件路径 (包含swh, mwd, mwp)
        """
        self.file_instant = file_instant
        self.file_wave = file_wave
        self.ds_instant = None
        self.ds_wave = None

        # 自动加载数据和计算风速风向
        self.load_data()
        self.calculate_wind_speed_direction()

    def load_data(self):
        """加载nc文件数据"""
        print("正在加载ERA5气象数据...")

        # 加载瞬时气象数据(风场、温度)
        self.ds_instant = xr.open_dataset(self.file_instant)
        print(f"✓ 已加载气象数据文件: {self.file_instant}")
        print(f"  - 变量: {list(self.ds_instant.data_vars)}")
        print(f"  - 空间分辨率: 0.25° × 0.25°")

        # 加载波浪数据
        self.ds_wave = xr.open_dataset(self.file_wave)
        print(f"✓ 已加载波浪数据文件: {self.file_wave}")
        print(f"  - 变量: {list(self.ds_wave.data_vars)}")
        print(f"  - 空间分辨率: 0.5° × 0.5°")

        # 显示数据基本信息
        self._print_data_info()

        return self

    def _print_data_info(self):
        """打印数据基本信息"""
        print("\n" + "=" * 60)
        print("数据基本信息:")
        print("=" * 60)

        # 气象数据信息
        print("【气象数据 (u10, v10, t2m)】")
        print(f"  时间范围: {self.ds_instant.valid_time.values[0]} 至 {self.ds_instant.valid_time.values[-1]}")
        print(f"  时间步数: {len(self.ds_instant.valid_time)} 小时")
        print(
            f"  纬度范围: {self.ds_instant.latitude.values.min():.2f}° 至 {self.ds_instant.latitude.values.max():.2f}°")
        print(
            f"  经度范围: {self.ds_instant.longitude.values.min():.2f}° 至 {self.ds_instant.longitude.values.max():.2f}°")
        print(f"  网格点数: {len(self.ds_instant.latitude)} × {len(self.ds_instant.longitude)}")

        # 波浪数据信息
        print("\n【波浪数据 (swh, mwd, mwp)】")
        print(f"  时间范围: {self.ds_wave.valid_time.values[0]} 至 {self.ds_wave.valid_time.values[-1]}")
        print(f"  时间步数: {len(self.ds_wave.valid_time)} 小时")
        print(f"  纬度范围: {self.ds_wave.latitude.values.min():.2f}° 至 {self.ds_wave.latitude.values.max():.2f}°")
        print(f"  经度范围: {self.ds_wave.longitude.values.min():.2f}° 至 {self.ds_wave.longitude.values.max():.2f}°")
        print(f"  网格点数: {len(self.ds_wave.latitude)} × {len(self.ds_wave.longitude)}")

        print("=" * 60 + "\n")

    # ==================== 新增便捷属性 ====================
    @property
    def lat(self):
        """气象数据纬度数组"""
        return self.ds_instant.latitude.values

    @property
    def lon(self):
        """气象数据经度数组"""
        return self.ds_instant.longitude.values

    @property
    def lat_wave(self):
        """波浪数据纬度数组"""
        return self.ds_wave.latitude.values

    @property
    def lon_wave(self):
        """波浪数据经度数组"""
        return self.ds_wave.longitude.values

    @property
    def n_times(self):
        """时间步数"""
        return len(self.ds_instant.valid_time)

    @property
    def time_values(self):
        """时间数组"""
        return self.ds_instant.valid_time.values

    def calculate_wind_speed_direction(self):
        """计算风速和风向"""
        print("正在计算风速和风向...")

        u10 = self.ds_instant['u10']
        v10 = self.ds_instant['v10']

        # 计算风速 (m/s)
        wind_speed = np.sqrt(u10 ** 2 + v10 ** 2)

        # 计算风向 (气象学风向,从北顺时针0-360度)
        wind_direction = (270 - np.arctan2(v10, u10) * 180 / np.pi) % 360

        # 添加到数据集
        self.ds_instant['wind_speed'] = wind_speed
        self.ds_instant['wind_direction'] = wind_direction

        self.ds_instant['wind_speed'].attrs = {
            'long_name': 'Wind Speed at 10m',
            'units': 'm/s',
            'description': 'Calculated from u10 and v10 components'
        }
        self.ds_instant['wind_direction'].attrs = {
            'long_name': 'Wind Direction at 10m',
            'units': 'degrees',
            'description': 'Meteorological direction (0=North, 90=East, 180=South, 270=West)'
        }

        print(f"✓ 风速范围: {float(wind_speed.min().values):.2f} - {float(wind_speed.max().values):.2f} m/s")
        print(f"✓ 风向范围: 0 - 360 度\n")

        return self

    def _clip_coordinates(self, lat, lon):
        """裁剪坐标到有效范围"""
        lat = np.clip(lat, self.lat.min(), self.lat.max())
        lon = np.clip(lon, self.lon.min(), self.lon.max())
        return lat, lon

    def _clip_wave_coordinates(self, lat, lon):
        """裁剪坐标到波浪数据有效范围"""
        lat = np.clip(lat, self.lat_wave.min(), self.lat_wave.max())
        lon = np.clip(lon, self.lon_wave.min(), self.lon_wave.max())
        return lat, lon

    def get_data_at_time(self, target_time):
        """
        获取指定时间的气象和波浪数据

        Parameters:
        -----------
        target_time : str or datetime or int
            目标时间,格式: '2025-10-01T00:00:00' 或 datetime对象 或 时间索引(int)

        Returns:
        --------
        dict : 包含各气象要素和波浪要素的字典（统一键名）
        """
        # 支持整数索引
        if isinstance(target_time, (int, np.integer)):
            target_time = np.clip(target_time, 0, self.n_times - 1)
            target_time = self.time_values[target_time]
        elif isinstance(target_time, str):
            target_time = pd.to_datetime(target_time)

        data_instant = self.ds_instant.sel(valid_time=target_time, method='nearest')
        data_wave = self.ds_wave.sel(valid_time=target_time, method='nearest')

        return {
            'time': target_time,
            # 气象数据
            'u10': data_instant['u10'].values,
            'v10': data_instant['v10'].values,
            'wind_speed': data_instant['wind_speed'].values,
            'wind_direction': data_instant['wind_direction'].values,
            't2m': data_instant['t2m'].values,
            'met_latitude': data_instant.latitude.values,
            'met_longitude': data_instant.longitude.values,
            # 波浪数据 - 统一键名
            'wave_height': data_wave['swh'].values,  # 原swh
            'wave_direction': data_wave['mwd'].values,  # 原mwd
            'wave_period': data_wave['mwp'].values,  # 原mwp
            'swh': data_wave['swh'].values,  # 保留原名兼容
            'mwd': data_wave['mwd'].values,
            'mwp': data_wave['mwp'].values,
            'wave_latitude': data_wave.latitude.values,
            'wave_longitude': data_wave.longitude.values
        }

    def get_data_at_point(self, lat, lon, time=None):
        """
        获取指定点的气象和波浪数据(支持时间序列)

        Parameters:
        -----------
        lat : float
            纬度 (注意：lat在前，lon在后)
        lon : float
            经度
        time : str or datetime or int or None
            时间,如果为None则返回整个时间序列
            支持整数索引

        Returns:
        --------
        dict : 气象和波浪数据（统一键名）
        """
        # 坐标边界检查
        lat, lon = self._clip_coordinates(lat, lon)

        if time is None:
            # 返回该点的时间序列
            data_met = self.ds_instant.sel(latitude=lat, longitude=lon, method='nearest')
            data_wave = self.ds_wave.sel(latitude=lat, longitude=lon, method='nearest')

            return {
                'time': data_met.valid_time.values,
                # 气象数据
                'u10': data_met['u10'].values,
                'v10': data_met['v10'].values,
                'wind_speed': data_met['wind_speed'].values,
                'wind_direction': data_met['wind_direction'].values,
                't2m': data_met['t2m'].values,
                # 波浪数据 - 统一键名
                'wave_height': data_wave['swh'].values,
                'wave_direction': data_wave['mwd'].values,
                'wave_period': data_wave['mwp'].values,
                'swh': data_wave['swh'].values,
                'mwd': data_wave['mwd'].values,
                'mwp': data_wave['mwp'].values,
                # 位置信息
                'lat': float(data_met.latitude.values),
                'lon': float(data_met.longitude.values)
            }
        else:
            # 支持整数索引
            if isinstance(time, (int, np.integer)):
                time = np.clip(time, 0, self.n_times - 1)
                time = self.time_values[time]
            elif isinstance(time, str):
                time = pd.to_datetime(time)

            data_met = self.ds_instant.sel(
                latitude=lat, longitude=lon,
                valid_time=time,
                method='nearest'
            )
            data_wave = self.ds_wave.sel(
                latitude=lat, longitude=lon,
                valid_time=time,
                method='nearest'
            )

            return {
                'time': time,
                # 气象数据
                'u10': float(data_met['u10'].values),
                'v10': float(data_met['v10'].values),
                'wind_speed': float(data_met['wind_speed'].values),
                'wind_direction': float(data_met['wind_direction'].values),
                't2m': float(data_met['t2m'].values),
                # 波浪数据 - 统一键名
                'wave_height': float(data_wave['swh'].values),
                'wave_direction': float(data_wave['mwd'].values),
                'wave_period': float(data_wave['mwp'].values),
                'swh': float(data_wave['swh'].values),
                'mwd': float(data_wave['mwd'].values),
                'mwp': float(data_wave['mwp'].values),
                # 位置信息
                'lat': float(data_met.latitude.values),
                'lon': float(data_met.longitude.values)
            }

    def get_data_at_point_by_index(self, lat, lon, time_idx):
        """
        通过时间索引获取指定点的数据（新增方法）

        Parameters:
        -----------
        lat : float
            纬度
        lon : float
            经度
        time_idx : int
            时间索引 (0 ~ n_times-1)

        Returns:
        --------
        dict : 气象和波浪数据
        """
        return self.get_data_at_point(lat, lon, time=time_idx)

    def close(self):
        """关闭数据集，释放资源"""
        if self.ds_instant is not None:
            self.ds_instant.close()
            self.ds_instant = None
        if self.ds_wave is not None:
            self.ds_wave.close()
            self.ds_wave = None
        print("✓ 数据集已关闭")

    def __del__(self):
        """析构函数"""
        try:
            self.close()
        except:
            pass

    def plot_wind_field(self, target_time, save_path=None):
        """绘制指定时间的风场分布图"""
        data = self.get_data_at_time(target_time)

        fig = plt.figure(figsize=(14, 10))
        ax = plt.axes(projection=ccrs.PlateCarree())

        ax.set_extent([98, 130, -2, 35], crs=ccrs.PlateCarree())

        ax.add_feature(cfeature.LAND, facecolor='lightgray')
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3)
        ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')

        lon, lat = np.meshgrid(data['met_longitude'], data['met_latitude'])
        wind_plot = ax.contourf(lon, lat, data['wind_speed'],
                                levels=15, cmap='YlOrRd',
                                transform=ccrs.PlateCarree())

        skip = 5
        ax.quiver(lon[::skip, ::skip], lat[::skip, ::skip],
                  data['u10'][::skip, ::skip], data['v10'][::skip, ::skip],
                  transform=ccrs.PlateCarree(),
                  scale=200, width=0.003, alpha=0.6)

        cbar = plt.colorbar(wind_plot, ax=ax, orientation='vertical', pad=0.05, shrink=0.8)
        cbar.set_label('风速 (m/s)', fontsize=12)

        shanghai_port = (121.5, 31.22)
        singapore_port = (103.85, 1.27)

        ax.plot(shanghai_port[0], shanghai_port[1], 'r*', markersize=15,
                transform=ccrs.PlateCarree(), label='上海港')
        ax.plot(singapore_port[0], singapore_port[1], 'b*', markersize=15,
                transform=ccrs.PlateCarree(), label='新加坡港')
        ax.legend(loc='upper right', fontsize=10)

        plt.title(f'ERA5 风场分布图\n时间: {target_time}', fontsize=14, fontweight='bold')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 图片已保存至: {save_path}")

        plt.tight_layout()
        plt.show()

        return fig, ax

    def plot_wave_field(self, target_time, save_path=None):
        """绘制指定时间的波浪场分布图"""
        data = self.get_data_at_time(target_time)

        fig = plt.figure(figsize=(14, 10))
        ax = plt.axes(projection=ccrs.PlateCarree())

        ax.set_extent([98, 130, -2, 35], crs=ccrs.PlateCarree())

        ax.add_feature(cfeature.LAND, facecolor='lightgray')
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3)
        ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')

        lon, lat = np.meshgrid(data['wave_longitude'], data['wave_latitude'])
        wave_plot = ax.contourf(lon, lat, data['wave_height'],
                                levels=15, cmap='Blues',
                                transform=ccrs.PlateCarree())

        wave_dir_rad = np.deg2rad(data['wave_direction'])
        wave_u = -np.sin(wave_dir_rad)
        wave_v = -np.cos(wave_dir_rad)

        skip = 3
        ax.quiver(lon[::skip, ::skip], lat[::skip, ::skip],
                  wave_u[::skip, ::skip], wave_v[::skip, ::skip],
                  transform=ccrs.PlateCarree(),
                  scale=30, width=0.003, alpha=0.7, color='darkblue')

        cbar = plt.colorbar(wave_plot, ax=ax, orientation='vertical', pad=0.05, shrink=0.8)
        cbar.set_label('有效波高 (m)', fontsize=12)

        shanghai_port = (121.5, 31.2)
        singapore_port = (103.85, 1.27)

        ax.plot(shanghai_port[0], shanghai_port[1], 'r*', markersize=15,
                transform=ccrs.PlateCarree(), label='上海港')
        ax.plot(singapore_port[0], singapore_port[1], 'b*', markersize=15,
                transform=ccrs.PlateCarree(), label='新加坡港')
        ax.legend(loc='upper right', fontsize=10)

        plt.title(f'ERA5 波浪场分布图\n时间: {target_time}', fontsize=14, fontweight='bold')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 图片已保存至: {save_path}")

        plt.tight_layout()
        plt.show()

        return fig, ax

    def plot_combined_field(self, target_time, save_path=None):
        """绘制风场和波浪场组合图"""
        data = self.get_data_at_time(target_time)

        fig = plt.figure(figsize=(18, 8))

        ax1 = plt.subplot(1, 2, 1, projection=ccrs.PlateCarree())
        ax1.set_extent([98, 130, -2, 35], crs=ccrs.PlateCarree())
        ax1.add_feature(cfeature.LAND, facecolor='lightgray')
        ax1.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax1.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')

        lon_met, lat_met = np.meshgrid(data['met_longitude'], data['met_latitude'])
        wind_plot = ax1.contourf(lon_met, lat_met, data['wind_speed'],
                                 levels=15, cmap='YlOrRd', transform=ccrs.PlateCarree())
        skip = 5
        ax1.quiver(lon_met[::skip, ::skip], lat_met[::skip, ::skip],
                   data['u10'][::skip, ::skip], data['v10'][::skip, ::skip],
                   transform=ccrs.PlateCarree(), scale=200, width=0.003, alpha=0.6)

        cbar1 = plt.colorbar(wind_plot, ax=ax1, orientation='vertical', pad=0.05, shrink=0.8)
        cbar1.set_label('风速 (m/s)', fontsize=11)
        ax1.set_title('风场分布', fontsize=13, fontweight='bold')

        ax2 = plt.subplot(1, 2, 2, projection=ccrs.PlateCarree())
        ax2.set_extent([98, 130, -2, 35], crs=ccrs.PlateCarree())
        ax2.add_feature(cfeature.LAND, facecolor='lightgray')
        ax2.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax2.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')

        lon_wave, lat_wave = np.meshgrid(data['wave_longitude'], data['wave_latitude'])
        wave_plot = ax2.contourf(lon_wave, lat_wave, data['wave_height'],
                                 levels=15, cmap='Blues', transform=ccrs.PlateCarree())

        wave_dir_rad = np.deg2rad(data['wave_direction'])
        wave_u = -np.sin(wave_dir_rad)
        wave_v = -np.cos(wave_dir_rad)
        skip = 3
        ax2.quiver(lon_wave[::skip, ::skip], lat_wave[::skip, ::skip],
                   wave_u[::skip, ::skip], wave_v[::skip, ::skip],
                   transform=ccrs.PlateCarree(), scale=30, width=0.003, alpha=0.7, color='darkblue')

        cbar2 = plt.colorbar(wave_plot, ax=ax2, orientation='vertical', pad=0.05, shrink=0.8)
        cbar2.set_label('有效波高 (m)', fontsize=11)
        ax2.set_title('波浪场分布', fontsize=13, fontweight='bold')

        for ax in [ax1, ax2]:
            ax.plot(121.5, 31.2, 'r*', markersize=12, transform=ccrs.PlateCarree())
            ax.plot(103.85, 1.27, 'b*', markersize=12, transform=ccrs.PlateCarree())

        plt.suptitle(f'ERA5 气象与波浪场分布图 - {target_time}', fontsize=15, fontweight='bold', y=0.98)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 图片已保存至: {save_path}")

        plt.tight_layout()
        plt.show()

        return fig, (ax1, ax2)

    def export_route_weather_data(self, route_points, output_file):
        """导出航线沿线的气象和波浪数据"""
        print(f"正在导出航线沿线气象和波浪数据...")

        results = []
        for i, (lon, lat) in enumerate(route_points):
            point_data = self.get_data_at_point(lat, lon)

            for t_idx, t in enumerate(point_data['time']):
                results.append({
                    'waypoint': i,
                    'longitude': lon,
                    'latitude': lat,
                    'time': t,
                    'u10': point_data['u10'][t_idx],
                    'v10': point_data['v10'][t_idx],
                    'wind_speed': point_data['wind_speed'][t_idx],
                    'wind_direction': point_data['wind_direction'][t_idx],
                    't2m': point_data['t2m'][t_idx],
                    'wave_height': point_data['wave_height'][t_idx],
                    'wave_direction': point_data['wave_direction'][t_idx],
                    'wave_period': point_data['wave_period'][t_idx]
                })

        df = pd.DataFrame(results)
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"✓ 数据已导出至: {output_file}")
        print(f"  共 {len(df)} 条记录\n")

        return df

    def get_statistics_summary(self):
        """获取气象和波浪数据的统计摘要"""
        stats = {
            'wind_speed': {
                'min': float(self.ds_instant['wind_speed'].min().values),
                'max': float(self.ds_instant['wind_speed'].max().values),
                'mean': float(self.ds_instant['wind_speed'].mean().values),
                'std': float(self.ds_instant['wind_speed'].std().values)
            },
            'wave_height': {
                'min': float(self.ds_wave['swh'].min().values),
                'max': float(self.ds_wave['swh'].max().values),
                'mean': float(self.ds_wave['swh'].mean().values),
                'std': float(self.ds_wave['swh'].std().values)
            },
            'wave_period': {
                'min': float(self.ds_wave['mwp'].min().values),
                'max': float(self.ds_wave['mwp'].max().values),
                'mean': float(self.ds_wave['mwp'].mean().values),
                'std': float(self.ds_wave['mwp'].std().values)
            }
        }

        print("=" * 60)
        print("气象与波浪数据统计摘要:")
        print("=" * 60)
        print(f"风速 (m/s):")
        print(f"  最小值: {stats['wind_speed']['min']:.2f}")
        print(f"  最大值: {stats['wind_speed']['max']:.2f}")
        print(f"  平均值: {stats['wind_speed']['mean']:.2f}")
        print(f"  标准差: {stats['wind_speed']['std']:.2f}")
        print(f"\n有效波高 (m):")
        print(f"  最小值: {stats['wave_height']['min']:.2f}")
        print(f"  最大值: {stats['wave_height']['max']:.2f}")
        print(f"  平均值: {stats['wave_height']['mean']:.2f}")
        print(f"  标准差: {stats['wave_height']['std']:.2f}")
        print(f"\n平均波周期 (s):")
        print(f"  最小值: {stats['wave_period']['min']:.2f}")
        print(f"  最大值: {stats['wave_period']['max']:.2f}")
        print(f"  平均值: {stats['wave_period']['mean']:.2f}")
        print(f"  标准差: {stats['wave_period']['std']:.2f}")
        print("=" * 60 + "\n")

        return stats


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 初始化会自动加载数据和计算风速风向
    loader = ERA5DataLoader(
        file_instant='data_stream-oper_stepType-instant.nc',
        file_wave='data_stream-wave_stepType-instant.nc'
    )

    # 获取统计摘要
    stats = loader.get_statistics_summary()

    # 使用整数索引获取数据
    data = loader.get_data_at_point(lat=31.2, lon=121.5, time=0)
    print(f"上海港 (时刻0):")
    print(f"  风速: {data['wind_speed']:.2f} m/s")
    print(f"  波高: {data['wave_height']:.2f} m")

    # 绘制图形
    loader.plot_combined_field(0, save_path='combined_field.png')

    print("数据加载和预处理完成!")