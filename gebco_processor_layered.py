import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation, binary_erosion, binary_opening, binary_closing
from scipy.ndimage import label as ndimage_label
from pathlib import Path

try:
    import rioxarray

    HAS_RIOXARRAY = True
except ImportError:
    HAS_RIOXARRAY = False
    print("警告: 未安装rioxarray，请运行: pip install rioxarray xarray")


class GEBCOProcessorLayered:
    NPY_VERSION = 3

    def __init__(self, tif_file: str = None, npy_file: str = None,
                 ship_draft: float = 16.0,
                 port_ukc: float = 2.0,
                 port_radius_km: float = 50,
                 open_sea_ukc_ratio: float = 0.2,
                 open_sea_min_ukc: float = 3.0,
                 buffer_km: int = 2,
                 resolution_m: int = 1000,
                 land_buffer_km: int = 1,
                 auto_rebuild: bool = True,
                 denoise_iterations: int = 2):

        self.tif_file = tif_file
        self.npy_file = npy_file
        self.ship_draft = ship_draft
        self.port_ukc = port_ukc
        self.port_radius_km = port_radius_km
        self.buffer_km = buffer_km
        self.resolution_m = resolution_m
        self.land_buffer_km = land_buffer_km
        self.auto_rebuild = auto_rebuild
        self.denoise_iterations = denoise_iterations

        # 计算所需水深
        self.port_required_depth = ship_draft + port_ukc
        self.open_sea_required_depth = ship_draft + max(
            ship_draft * open_sea_ukc_ratio, open_sea_min_ukc)

        # 关键港口
        self.key_ports = {
            'shanghai': (122.10, 31.40),
            'singapore': (103.80, 1.20),
        }

        # === 双栅格 ===
        self.grid_map = None
        self.land_only_map = None
        self.elevation_data = None

        # === 【修复】栅格尺寸（独立于grid_map存储）===
        self._grid_shape = None  # (rows, cols)

        self.bounds_mercator = None
        self.bounds_geo = {
            'lon_min': 98.0, 'lon_max': 130.0,
            'lat_min': -2.0, 'lat_max': 35.0
        }

        # 加载数据
        self._initialize_data()

    def _initialize_data(self):
        """初始化数据"""
        npy_exists = self.npy_file and Path(self.npy_file).exists()
        tif_exists = self.tif_file and Path(self.tif_file).exists()

        if npy_exists:
            load_success = self._load_from_npy()
            if load_success:
                return
            if tif_exists and self.auto_rebuild:
                print("\n尝试从tif文件重建...")
                self._load_and_process_tif()
                return
            else:
                raise RuntimeError(
                    f"npy文件格式不兼容且无法重建。\n"
                    f"请提供tif_file参数或删除旧的npy文件后重新处理。"
                )
        elif tif_exists:
            self._load_and_process_tif()
        else:
            raise FileNotFoundError(
                "需要提供有效的tif_file或npy_file\n"
                f"  tif_file: {self.tif_file}\n"
                f"  npy_file: {self.npy_file}"
            )

    def _load_from_npy(self) -> bool:
        """从npy文件加载"""
        print(f"正在加载: {self.npy_file}")

        try:
            data = np.load(self.npy_file, allow_pickle=True)
        except Exception as e:
            print(f"✗ 文件读取失败: {e}")
            return False

        if isinstance(data, np.ndarray):
            if data.dtype == object and data.ndim == 0:
                data_dict = data.item()

                if isinstance(data_dict, dict):
                    version = data_dict.get('version', 1)

                    if version >= 2 and 'grid_map' in data_dict and 'land_only_map' in data_dict:
                        self.grid_map = data_dict['grid_map']
                        self.land_only_map = data_dict['land_only_map']
                        self.bounds_mercator = data_dict.get('bounds_mercator')

                        # 【修复】设置栅格尺寸
                        self._grid_shape = self.grid_map.shape

                        self._calculate_mercator_bounds()

                        print(f"✓ 加载成功 (v{version}格式)")
                        print(f"  grid_map: {self.grid_map.shape}")
                        print(f"  land_only_map: {self.land_only_map.shape}")
                        return True
                    else:
                        print(f"✗ 旧格式npy (v{version})，需要重建")
                        return False

            elif data.ndim == 2:
                print("✗ 检测到旧格式npy（单一数组），需要重建")
                return False

        print(f"✗ 未知的npy格式: {type(data)}")
        return False

    def _load_and_process_tif(self):
        """从GEBCO tif文件处理"""
        if not HAS_RIOXARRAY:
            raise ImportError("需要安装rioxarray: pip install rioxarray xarray")

        print(f"\n正在处理tif文件: {self.tif_file}")
        print("这可能需要几分钟...")

        rds = rioxarray.open_rasterio(self.tif_file, chunks=True)

        bounds = (self.bounds_geo['lon_min'], self.bounds_geo['lat_min'],
                  self.bounds_geo['lon_max'], self.bounds_geo['lat_max'])
        print(f"裁剪区域: {bounds}")
        rds_clipped = rds.rio.clip_box(*bounds)

        print("投影转换 (EPSG:3857)...")
        rds_reprojected = rds_clipped.rio.reproject(
            "EPSG:3857", resolution=self.resolution_m)

        self.elevation_data = rds_reprojected.values[0]
        print(f"栅格尺寸: {self.elevation_data.shape}")

        # 【修复】立即设置栅格尺寸，在调用 _build_dual_grids 之前
        self._grid_shape = self.elevation_data.shape

        self.bounds_mercator = {
            'x_min': float(rds_reprojected.x.min()),
            'x_max': float(rds_reprojected.x.max()),
            'y_min': float(rds_reprojected.y.min()),
            'y_max': float(rds_reprojected.y.max()),
        }

        # 【新增】打印坐标体系诊断信息
        self._print_coordinate_diagnostics()

        self._build_dual_grids()

    def _print_coordinate_diagnostics(self):
        """打印坐标体系诊断信息"""
        print("\n" + "=" * 60)
        print("坐标体系诊断")
        print("=" * 60)

        print(f"\n地理范围 (WGS84):")
        print(f"  经度: {self.bounds_geo['lon_min']:.2f}° ~ {self.bounds_geo['lon_max']:.2f}°")
        print(f"  纬度: {self.bounds_geo['lat_min']:.2f}° ~ {self.bounds_geo['lat_max']:.2f}°")

        print(f"\nMercator范围 (EPSG:3857):")
        print(f"  X: {self.bounds_mercator['x_min']:,.0f} ~ {self.bounds_mercator['x_max']:,.0f} m")
        print(f"  Y: {self.bounds_mercator['y_min']:,.0f} ~ {self.bounds_mercator['y_max']:,.0f} m")

        print(f"\n栅格信息:")
        print(f"  尺寸: {self._grid_shape[0]} 行 × {self._grid_shape[1]} 列")
        print(f"  标称分辨率: {self.resolution_m} m/像素 (赤道处)")

        # 测试港口坐标转换
        print(f"\n港口坐标转换测试:")
        for name, (lon, lat) in self.key_ports.items():
            row, col = self.lonlat_to_grid(lon, lat)
            if row is not None:
                # 计算该纬度的实际分辨率
                lat_factor = self._get_latitude_scale_factor(lat)
                actual_res = self.resolution_m / lat_factor
                print(f"  {name}: ({lon:.2f}°, {lat:.2f}°) → 像素({row}, {col})")
                print(f"         纬度校正因子: {lat_factor:.4f}, 实际分辨率: {actual_res:.0f} m/像素")
            else:
                print(f"  {name}: ({lon:.2f}°, {lat:.2f}°) → ⚠ 超出范围!")
                # 【新增】详细诊断
                self._diagnose_out_of_bounds(lon, lat, name)

    def _diagnose_out_of_bounds(self, lon: float, lat: float, name: str):
        """诊断为什么坐标超出范围"""
        x, y = self._lonlat_to_mercator(lon, lat)

        print(f"         诊断信息:")
        print(f"         Mercator坐标: ({x:,.0f}, {y:,.0f})")
        print(f"         X范围: [{self.bounds_mercator['x_min']:,.0f}, {self.bounds_mercator['x_max']:,.0f}]")
        print(f"         Y范围: [{self.bounds_mercator['y_min']:,.0f}, {self.bounds_mercator['y_max']:,.0f}]")

        x_in = self.bounds_mercator['x_min'] <= x <= self.bounds_mercator['x_max']
        y_in = self.bounds_mercator['y_min'] <= y <= self.bounds_mercator['y_max']

        print(f"         X在范围内: {x_in}, Y在范围内: {y_in}")

    def _get_latitude_scale_factor(self, lat: float) -> float:
        return np.cos(np.radians(lat))

    def _km_to_pixels_at_latitude(self, km: float, lat: float) -> int:
        # Mercator投影中，实际地面距离 = 像素数 × resolution_m / cos(lat)
        # 所以 像素数 = km × 1000 × cos(lat) / resolution_m
        scale_factor = self._get_latitude_scale_factor(lat)
        pixels = int(km * 1000 * scale_factor / self.resolution_m)
        return max(1, pixels)  # 至少1像素

    # ==================== 坐标转换（修复版）====================

    def _lonlat_to_mercator(self, lon: float, lat: float) -> tuple:
        """经纬度 → Web Mercator"""
        x = lon * 20037508.34 / 180
        y = np.log(np.tan((90 + lat) * np.pi / 360)) / (np.pi / 180)
        y = y * 20037508.34 / 180
        return x, y

    def _mercator_to_lonlat(self, x: float, y: float) -> tuple:
        """Web Mercator → 经纬度"""
        lon = x * 180 / 20037508.34
        lat = np.arctan(np.sinh(y * np.pi / 20037508.34)) * 180 / np.pi
        return lon, lat

    def _calculate_mercator_bounds(self):
        """计算/补充Mercator边界"""
        if self.bounds_mercator is None:
            x_min, y_min = self._lonlat_to_mercator(
                self.bounds_geo['lon_min'], self.bounds_geo['lat_min'])
            x_max, y_max = self._lonlat_to_mercator(
                self.bounds_geo['lon_max'], self.bounds_geo['lat_max'])
            self.bounds_mercator = {
                'x_min': x_min, 'x_max': x_max,
                'y_min': y_min, 'y_max': y_max
            }

    def lonlat_to_grid(self, lon: float, lat: float) -> tuple:
        # 【修复】使用 _grid_shape 而不是 grid_map
        if self._grid_shape is None:
            print(f"  ⚠ 警告: _grid_shape 未初始化")
            return None, None

        self._calculate_mercator_bounds()

        x, y = self._lonlat_to_mercator(lon, lat)
        rows, cols = self._grid_shape

        x_range = self.bounds_mercator['x_max'] - self.bounds_mercator['x_min']
        col = int((x - self.bounds_mercator['x_min']) / x_range * cols)

        y_range = self.bounds_mercator['y_max'] - self.bounds_mercator['y_min']
        row = int((self.bounds_mercator['y_max'] - y) / y_range * rows)

        if row < 0 or row >= rows or col < 0 or col >= cols:
            return None, None

        return row, col

    def grid_to_lonlat(self, row: int, col: int) -> tuple:
        """栅格索引 → 经纬度"""
        if self._grid_shape is None:
            return None, None

        self._calculate_mercator_bounds()
        rows, cols = self._grid_shape

        x_range = self.bounds_mercator['x_max'] - self.bounds_mercator['x_min']
        y_range = self.bounds_mercator['y_max'] - self.bounds_mercator['y_min']

        x = self.bounds_mercator['x_min'] + (col + 0.5) / cols * x_range
        y = self.bounds_mercator['y_max'] - (row + 0.5) / rows * y_range

        return self._mercator_to_lonlat(x, y)

    # ==================== 形态学处理 ====================

    def _morphological_denoise(self, binary_mask: np.ndarray,
                               iterations: int = 2) -> np.ndarray:
        """形态学去噪"""
        if iterations <= 0:
            return binary_mask

        struct = np.array([[0, 1, 0],
                           [1, 1, 1],
                           [0, 1, 0]], dtype=bool)

        result = binary_mask.copy()

        for _ in range(iterations):
            result = binary_opening(result, structure=struct)
            result = binary_closing(result, structure=struct)

        return result

    def _remove_small_regions(self, binary_mask: np.ndarray,
                              min_size: int = 100) -> np.ndarray:
        """去除小的孤立区域"""
        labeled, num_features = ndimage_label(binary_mask)

        if num_features == 0:
            return binary_mask

        region_sizes = np.bincount(labeled.ravel())
        small_regions = region_sizes < min_size
        small_regions[0] = False

        result = binary_mask.copy()
        for region_id in np.where(small_regions)[0]:
            result[labeled == region_id] = False

        return result

    # ==================== 双栅格构建（修复版）====================

    def _build_dual_grids(self):
        """构建双栅格系统（修复版）"""
        print("\n" + "=" * 60)
        print("构建双栅格系统 (修复版)")
        print("=" * 60)

        rows, cols = self.elevation_data.shape
        water_depth = -self.elevation_data

        # ========== 基础掩膜 ==========
        mask_land = self.elevation_data >= 0

        # 港区掩膜（现在应该能正常工作了）
        port_mask = self._create_port_mask(rows, cols)

        # 浅水区检测
        mask_open_shallow_raw = (water_depth < self.open_sea_required_depth) & (~port_mask) & (~mask_land)

        print(f"\n浅水区去噪处理:")
        print(f"  原始浅水像元: {np.sum(mask_open_shallow_raw):,}")

        mask_open_shallow = self._morphological_denoise(
            mask_open_shallow_raw,
            iterations=self.denoise_iterations
        )
        print(f"  形态学去噪后: {np.sum(mask_open_shallow):,}")

        mask_open_shallow = self._remove_small_regions(mask_open_shallow, min_size=100)
        print(f"  去除小区域后: {np.sum(mask_open_shallow):,}")

        # ========== 1. 构建 land_only_map ==========
        print(f"\n[1] 构建 land_only_map (可视化用)")
        print(f"    陆地缓冲: {self.land_buffer_km} 像素")

        mask_land_clean = self._morphological_denoise(mask_land, iterations=1)

        if self.land_buffer_km > 0:
            land_buffered = binary_dilation(mask_land_clean, iterations=self.land_buffer_km)
        else:
            land_buffered = mask_land_clean.copy()

        self.land_only_map = self._clear_port_access(
            land_buffered.astype(np.int8),
            clearance_pixels=3
        )

        land_obstacle_count = np.sum(self.land_only_map)
        print(f"    障碍像元: {land_obstacle_count:,} ({land_obstacle_count / self.land_only_map.size * 100:.2f}%)")

        # ========== 2. 构建 grid_map ==========
        print(f"\n[2] 构建 grid_map (优化/碰撞检测用)")
        print(f"    完整缓冲: {self.buffer_km} 像素")
        print(f"    港区水深要求: {self.port_required_depth:.1f}m")
        print(f"    外海水深要求: {self.open_sea_required_depth:.1f}m")

        obstacle_combined = mask_land_clean | mask_open_shallow

        if self.buffer_km > 0:
            obstacle_buffered = binary_dilation(obstacle_combined, iterations=self.buffer_km)
        else:
            obstacle_buffered = obstacle_combined.copy()

        self.grid_map = self._clear_port_access(
            obstacle_buffered.astype(np.int8),
            clearance_pixels=3
        )

        full_obstacle_count = np.sum(self.grid_map)
        print(f"    障碍像元: {full_obstacle_count:,} ({full_obstacle_count / self.grid_map.size * 100:.2f}%)")

        # ========== 统计汇总 ==========
        print("\n" + "-" * 40)
        print("双栅格构建完成:")
        print(f"  land_only_map: {np.sum(self.land_only_map):,} 障碍像元 (仅陆地)")
        print(f"  grid_map:      {np.sum(self.grid_map):,} 障碍像元 (陆地+浅水)")
        print(f"  差异:          {np.sum(self.grid_map) - np.sum(self.land_only_map):,} 像元 (浅水区)")

        self._verify_ports()

    def _create_port_mask(self, rows: int, cols: int) -> np.ndarray:
        port_mask = np.zeros((rows, cols), dtype=bool)

        print(f"\n生成港区掩膜:")
        print(f"  标称半径: {self.port_radius_km} km")

        for name, (lon, lat) in self.key_ports.items():
            row, col = self.lonlat_to_grid(lon, lat)
            if row is None:
                print(f"  ⚠ {name}: 超出范围 (lon={lon}, lat={lat})")
                continue

            # 【修复】使用纬度校正的像素半径
            port_radius_pixels = self._km_to_pixels_at_latitude(self.port_radius_km, lat)

            y_indices, x_indices = np.ogrid[:rows, :cols]
            distance = np.sqrt((y_indices - row) ** 2 + (x_indices - col) ** 2)
            circle_mask = distance <= port_radius_pixels
            port_mask |= circle_mask

            print(f"  {name}: ({lon:.2f}°, {lat:.2f}°) → 像素({row}, {col})")
            print(
                f"         纬度校正半径: {port_radius_pixels} 像素 (原始: {int(self.port_radius_km * 1000 / self.resolution_m)} 像素)")

        total_port = np.sum(port_mask)
        print(f"  港区总面积: {total_port:,} 像元")

        return port_mask

    def _clear_port_access(self, obstacle_map: np.ndarray,
                           clearance_pixels: int = 3) -> np.ndarray:
        """强制清除港口点周围障碍"""
        cleared_map = obstacle_map.copy()
        rows, cols = cleared_map.shape

        for name, (lon, lat) in self.key_ports.items():
            row, col = self.lonlat_to_grid(lon, lat)
            if row is None:
                continue

            y_indices, x_indices = np.ogrid[:rows, :cols]
            distance = np.sqrt((y_indices - row) ** 2 + (x_indices - col) ** 2)
            clear_mask = distance <= clearance_pixels
            cleared_map[clear_mask] = 0

        return cleared_map

    def _verify_ports(self):
        """验证港口可达性"""
        print("\n验证港口可达性:")
        all_ok = True

        for name, (lon, lat) in self.key_ports.items():
            row, col = self.lonlat_to_grid(lon, lat)
            if row is None:
                print(f"  {name:12s}: ⚠ 超出范围")
                all_ok = False
                continue

            nav_grid = self.grid_map[row, col] == 0
            nav_land = self.land_only_map[row, col] == 0

            status_grid = "✓" if nav_grid else "✗"
            status_land = "✓" if nav_land else "✗"

            print(f"  {name:12s}: grid_map={status_grid}, land_only={status_land}")

            if not nav_grid:
                all_ok = False

        if all_ok:
            print("✓ 所有港口在双栅格中均可达")
        else:
            print("⚠ 部分港口不可达，请检查参数")

    # ==================== 导航检测 ====================

    def is_navigable(self, lon: float, lat: float) -> bool:
        """检查单点是否可航行"""
        row, col = self.lonlat_to_grid(lon, lat)
        if row is None:
            return False
        return self.grid_map[row, col] == 0

    def is_segment_navigable(self, lon1: float, lat1: float,
                             lon2: float, lat2: float,
                             check_interval: int = 1) -> bool:
        """检查线段是否完全可航行"""
        row1, col1 = self.lonlat_to_grid(lon1, lat1)
        row2, col2 = self.lonlat_to_grid(lon2, lat2)

        if row1 is None or row2 is None:
            return False

        if self.grid_map[row1, col1] != 0 or self.grid_map[row2, col2] != 0:
            return False

        pixels = self._bresenham_line(row1, col1, row2, col2)

        for i in range(0, len(pixels), max(1, check_interval)):
            r, c = pixels[i]
            if self.grid_map[r, c] != 0:
                return False

        if len(pixels) > 0:
            r, c = pixels[-1]
            if self.grid_map[r, c] != 0:
                return False

        return True

    def _bresenham_line(self, r0: int, c0: int, r1: int, c1: int) -> list:
        """Bresenham直线算法"""
        pixels = []
        dr = abs(r1 - r0)
        dc = abs(c1 - c0)
        sr = 1 if r0 < r1 else -1
        sc = 1 if c0 < c1 else -1
        err = dr - dc

        r, c = r0, c0
        while True:
            pixels.append((r, c))
            if r == r1 and c == c1:
                break
            e2 = 2 * err
            if e2 > -dc:
                err -= dc
                r += sr
            if e2 < dr:
                err += dr
                c += sc

        return pixels

    def check_route_collision(self, positions: list) -> dict:
        """检查整条航线碰撞情况"""
        if len(positions) < 2:
            return {'valid': True, 'collision_segments': [],
                    'collision_rate': 0.0, 'total_segments': 0}

        collision_segments = []

        for i in range(len(positions) - 1):
            lon1, lat1 = positions[i]
            lon2, lat2 = positions[i + 1]

            if not self.is_segment_navigable(lon1, lat1, lon2, lat2, check_interval=1):
                collision_segments.append({
                    'index': i,
                    'start': (lon1, lat1),
                    'end': (lon2, lat2)
                })

        total = len(positions) - 1
        return {
            'valid': len(collision_segments) == 0,
            'collision_segments': collision_segments,
            'collision_rate': len(collision_segments) / total if total > 0 else 0,
            'total_segments': total
        }

    # ==================== 保存/加载 ====================

    def save_grid(self, filepath: str):
        """保存双栅格"""
        data_dict = {
            'version': self.NPY_VERSION,
            'grid_map': self.grid_map,
            'land_only_map': self.land_only_map,
            'bounds_mercator': self.bounds_mercator,
            'bounds_geo': self.bounds_geo,
            'grid_shape': self._grid_shape,  # 【新增】保存栅格尺寸
            'params': {
                'ship_draft': self.ship_draft,
                'port_ukc': self.port_ukc,
                'port_radius_km': self.port_radius_km,
                'buffer_km': self.buffer_km,
                'land_buffer_km': self.land_buffer_km,
                'resolution_m': self.resolution_m,
                'denoise_iterations': self.denoise_iterations,
            }
        }

        np.save(filepath, data_dict, allow_pickle=True)
        print(f"\n✓ 双栅格已保存: {filepath}")
        print(f"  版本: v{self.NPY_VERSION}")
        print(f"  grid_map: {self.grid_map.shape}")
        print(f"  land_only_map: {self.land_only_map.shape}")

    # ==================== 可视化 ====================

    def _create_geo_ticks(self, ax, rows, cols, n_ticks=6):
        """创建地理坐标刻度"""
        self._calculate_mercator_bounds()

        col_positions = np.linspace(0, cols - 1, n_ticks)
        lon_labels = []
        for col in col_positions:
            lon, _ = self.grid_to_lonlat(rows // 2, int(col))
            if lon is not None:
                lon_labels.append(f'{lon:.1f}°E')
            else:
                lon_labels.append('')
        ax.set_xticks(col_positions)
        ax.set_xticklabels(lon_labels)

        row_positions = np.linspace(0, rows - 1, n_ticks)
        lat_labels = []
        for row in row_positions:
            _, lat = self.grid_to_lonlat(int(row), cols // 2)
            if lat is not None:
                if lat >= 0:
                    lat_labels.append(f'{lat:.1f}°N')
                else:
                    lat_labels.append(f'{-lat:.1f}°S')
            else:
                lat_labels.append('')
        ax.set_yticks(row_positions)
        ax.set_yticklabels(lat_labels)

    def plot_grid(self, route_positions: list = None,
                  title: str = None, save_path: str = None,
                  figsize: tuple = (14, 16),
                  show_land_only: bool = True,
                  show_collision_check: bool = True,
                  show_geo_coords: bool = True,
                  clean_mode: bool = False):  # 新增参数
        """可视化栅格和航线

        Args:
            clean_mode: True时生成无任何标注的纯净图（无标题、图例、坐标轴、港口标记等）
        """

        if clean_mode:
            # 纯净模式：无边距、无标注
            fig, ax = plt.subplots(figsize=figsize, facecolor='white')
            fig.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
        else:
            fig, ax = plt.subplots(figsize=figsize)

        if show_land_only and self.land_only_map is not None:
            display_map = self.land_only_map
            map_label = "仅陆地障碍"
        else:
            display_map = self.grid_map
            map_label = "完整障碍(陆地+浅水)"

        rows, cols = display_map.shape
        ax.imshow(display_map, cmap='gray_r', origin='upper', aspect='equal')

        if not clean_mode:
            # 原有的坐标轴、港口标记等（clean_mode关闭时才显示）
            if show_geo_coords:
                self._create_geo_ticks(ax, rows, cols)
                ax.set_xlabel('经度', fontsize=11)
                ax.set_ylabel('纬度', fontsize=11)
            else:
                ax.set_xlabel('X (像素)', fontsize=11)
                ax.set_ylabel('Y (像素)', fontsize=11)

            # 港口标记
            for name, (lon, lat) in self.key_ports.items():
                row, col = self.lonlat_to_grid(lon, lat)
                if row is not None:
                    ax.plot(col, row, 'c*', markersize=15,
                            markeredgecolor='blue', markeredgewidth=1.5)
                    label_text = f'{name}\n({lon:.1f}°, {lat:.1f}°)'
                    ax.text(col + 20, row, label_text, fontsize=9, color='blue',
                            bbox=dict(boxstyle='round,pad=0.3',
                                      facecolor='yellow', alpha=0.7))

        # 绘制航线（clean_mode下也保留，但更简洁）
        collision_info = None
        if route_positions and len(route_positions) > 1:
            grid_coords = []
            for lon, lat in route_positions:
                row, col = self.lonlat_to_grid(lon, lat)
                if row is not None:
                    grid_coords.append((col, row))

            if grid_coords:
                coords = np.array(grid_coords)

                if clean_mode:
                    # 纯净模式：只显示航线，无标记点
                    ax.plot(coords[:, 0], coords[:, 1], 'r-',
                            linewidth=2.5, zorder=5)
                else:
                    # 正常模式：显示所有标记
                    ax.plot(coords[:, 0], coords[:, 1], 'r-',
                            linewidth=2.5, label='优化航线', zorder=5)
                    ax.plot(coords[:, 0], coords[:, 1], 'ro', markersize=4, zorder=5)

                    ax.plot(coords[0, 0], coords[0, 1], 'g*',
                            markersize=25, label='起点', zorder=10)
                    ax.plot(coords[-1, 0], coords[-1, 1], 'm*',
                            markersize=25, label='终点', zorder=10)

                    if show_collision_check:
                        collision_info = self.check_route_collision(route_positions)

                        if collision_info['collision_segments']:
                            first_collision = True
                            for seg in collision_info['collision_segments']:
                                idx = seg['index']
                                label = '碰撞段(穿越障碍)' if first_collision else ''
                                ax.plot([coords[idx, 0], coords[idx + 1, 0]],
                                        [coords[idx, 1], coords[idx + 1, 1]],
                                        'y-', linewidth=5, alpha=0.8,
                                        label=label, zorder=6)
                                first_collision = False

        if not clean_mode:
            # 标题和图例
            if title:
                ax.set_title(title, fontsize=14, fontweight='bold')
            else:
                title_text = f'航行栅格 [{map_label}]'
                if collision_info:
                    if collision_info['valid']:
                        title_text += '\n✓ 航线无碰撞'
                    else:
                        title_text += f"\n⚠ 碰撞段: {len(collision_info['collision_segments'])}/{collision_info['total_segments']}"
                ax.set_title(title_text, fontsize=14, fontweight='bold')

            ax.legend(loc='upper right', fontsize=11)

            scale_text = f'分辨率: {self.resolution_m}m/像素 (赤道处)'
            ax.text(0.02, 0.02, scale_text, transform=ax.transAxes, fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        else:
            # 纯净模式：移除所有坐标轴元素
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis('off')

        if not clean_mode:
            plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight',
                        facecolor='white', pad_inches=0 if clean_mode else 0.1)
            print(f"✓ 图片已保存: {save_path}")

        plt.show()

        return collision_info

    def plot_dual_comparison(self, route_positions: list = None,
                             save_path: str = None,
                             show_geo_coords: bool = True):
        """并排对比双栅格"""
        fig, axes = plt.subplots(1, 2, figsize=(24, 11))

        maps_info = [
            (self.land_only_map, '可视化用: 仅陆地障碍', 'Greys'),
            (self.grid_map, '优化用: 完整障碍(陆地+浅水)', 'Greys')
        ]

        rows, cols = self.grid_map.shape

        for ax, (map_data, label, cmap) in zip(axes, maps_info):
            ax.imshow(map_data, cmap=cmap, origin='upper', aspect='equal')

            if show_geo_coords:
                self._create_geo_ticks(ax, rows, cols)
                ax.set_xlabel('经度', fontsize=10)
                ax.set_ylabel('纬度', fontsize=10)

            for name, (lon, lat) in self.key_ports.items():
                row, col = self.lonlat_to_grid(lon, lat)
                if row is not None:
                    ax.plot(col, row, 'c*', markersize=12)
                    ax.text(col + 15, row, f'{name}\n({lon:.1f}°,{lat:.1f}°)',
                            fontsize=8, color='blue')

            if route_positions and len(route_positions) > 1:
                coords = []
                for lon, lat in route_positions:
                    row, col = self.lonlat_to_grid(lon, lat)
                    if row is not None:
                        coords.append((col, row))
                if coords:
                    coords = np.array(coords)
                    ax.plot(coords[:, 0], coords[:, 1], 'r-', linewidth=2)
                    ax.plot(coords[0, 0], coords[0, 1], 'g*', markersize=20)
                    ax.plot(coords[-1, 0], coords[-1, 1], 'm*', markersize=20)

            obstacle_count = np.sum(map_data)
            ax.set_title(f'{label}\n障碍: {obstacle_count:,} 像元',
                         fontsize=12, fontweight='bold')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 对比图已保存: {save_path}")

        plt.show()


# ==================== 便捷函数 ====================

def process_gebco(tif_file: str = "gebco_2025.tif",
                  output_npy: str = "shanghai_singapore_grid.npy",
                  ship_draft: float = 16.0,
                  port_radius_km: float = 50,
                  buffer_km: int = 2,
                  land_buffer_km: int = 1,
                  denoise_iterations: int = 2):
    """处理GEBCO文件生成双栅格"""
    print("=" * 70)
    print("GEBCO地形处理 - 双栅格版 (完整修复版)")
    print("=" * 70)

    processor = GEBCOProcessorLayered(
        tif_file=tif_file,
        ship_draft=ship_draft,
        port_ukc=2.0,
        port_radius_km=port_radius_km,
        buffer_km=buffer_km,
        land_buffer_km=land_buffer_km,
        resolution_m=1000,
        denoise_iterations=denoise_iterations
    )

    processor.save_grid(output_npy)
    processor.plot_dual_comparison(save_path="dual_grid_comparison.png")

    return processor


if __name__ == "__main__":
    processor = process_gebco(
        tif_file="gebco_2025.tif",
        output_npy="shanghai_singapore_grid.npy",
        ship_draft=16.0,
        port_radius_km=50,
        denoise_iterations=2
    )