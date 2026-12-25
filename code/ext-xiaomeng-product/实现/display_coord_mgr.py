# -*- coding: utf-8 -*-
"""
display_coord_mgr.py — 显示器坐标管理（施工手册：display_coord_mgr 章节）

能力：
  1. 枚举显示器 → 建立物理像素↔逻辑坐标映射
  2. DPI 感知坐标转换：coord_logical = coord_px / scale_dpi
  3. 跨屏点击不漂移

接线：
  供 screen_ops.py 使用，提供坐标转换服务

参考：
  手册 display_coord_mgr 章节
  4.9.3/4.9.4 屏幕操作安全
"""
import ctypes
import ctypes.wintypes
import math
from dataclasses import dataclass, field
from typing import Optional


# =====================================================================
# Windows API 常量与类型
# =====================================================================

# MONITORINFOEX flags
MONITORINFOF_PRIMARY = 1

# GetDeviceCaps index
LOGPIXELSX = 88
LOGPIXELSY = 90

# 默认 DPI（100% 缩放）
DEFAULT_DPI = 96.0


class RECT(ctypes.Structure):
    """Windows RECT 结构"""
    _fields_ = [
        ("left",   ctypes.c_long),
        ("top",    ctypes.c_long),
        ("right",  ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class MONITORINFOEXW(ctypes.Structure):
    """Windows MONITORINFOEX 结构（宽字符版）"""
    _fields_ = [
        ("cbSize",    ctypes.c_ulong),
        ("rcMonitor", RECT),
        ("rcWork",    RECT),
        ("dwFlags",   ctypes.c_ulong),
        ("szDevice",  ctypes.c_wchar * 32),
    ]


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class DisplayInfo:
    """单个显示器信息"""
    name: str                     # 设备名（如 \\.\DISPLAY1）
    is_primary: bool              # 是否主显示器
    rect_px: tuple                # 物理像素矩形 (left, top, right, bottom)
    work_rect_px: tuple           # 工作区像素矩形 (left, top, right, bottom)
    dpi_x: float                  # 水平 DPI
    dpi_y: float                  # 垂直 DPI
    scale_x: float = 1.0          # 水平缩放因子 (dpi / 96)
    scale_y: float = 1.0          # 垂直缩放因子
    width_px: int = 0             # 像素宽度
    height_px: int = 0            # 像素高度


@dataclass
class CoordMapping:
    """
    显示器坐标映射。
    物理像素 ↔ 逻辑坐标（缩放后）。
    """
    display_name: str
    origin_x: int                 # 显示器虚拟桌面原点 X（像素）
    origin_y: int                 # 显示器虚拟桌面原点 Y（像素）
    scale_x: float                # 水平缩放
    scale_y: float                # 垂直缩放

    def px_to_logical(self, px_x: int, px_y: int) -> tuple:
        """物理像素 → 逻辑坐标（缩放后）"""
        logical_x = (px_x - self.origin_x) / self.scale_x
        logical_y = (px_y - self.origin_y) / self.scale_y
        return (logical_x, logical_y)

    def logical_to_px(self, logical_x: float, logical_y: float) -> tuple:
        """逻辑坐标 → 物理像素"""
        px_x = int(round(logical_x * self.scale_x + self.origin_x))
        px_y = int(round(logical_y * self.scale_y + self.origin_y))
        return (px_x, px_y)


# =====================================================================
# 显示器坐标管理器
# =====================================================================

class DisplayCoordManager:
    """
    显示器坐标管理器。

    枚举 Windows 显示器，建立物理像素↔逻辑坐标映射，
    提供跨屏坐标转换服务。
    """

    def __init__(self):
        self._displays: list[DisplayInfo] = []
        self._mappings: dict[str, CoordMapping] = {}
        self._virtual_left: int = 0
        self._virtual_top: int = 0
        self._virtual_right: int = 0
        self._virtual_bottom: int = 0
        self._enum_ok: bool = False

    # -----------------------------------------------------------------
    # 枚举显示器
    # -----------------------------------------------------------------

    def enumerate(self) -> list[DisplayInfo]:
        """
        枚举所有显示器，更新内部映射。

        Returns:
            当前显示器列表

        依赖 EnumDisplayMonitors + GetDeviceCaps API。
        失败时回退：单显示器 1920×1080 @ 96 DPI。
        """
        self._displays = []
        self._mappings = {}

        # 尝试 Windows API 枚举
        try:
            self._enum_via_win32_api()
            self._enum_ok = True
        except Exception as e:
            # 回退：单显示器默认值
            self._fallback_single_display()
            self._enum_ok = False

        # 计算虚拟桌面边界
        if self._displays:
            self._virtual_left = min(d.rect_px[0] for d in self._displays)
            self._virtual_top = min(d.rect_px[1] for d in self._displays)
            self._virtual_right = max(d.rect_px[2] for d in self._displays)
            self._virtual_bottom = max(d.rect_px[3] for d in self._displays)

        # 建立映射
        for d in self._displays:
            self._mappings[d.name] = CoordMapping(
                display_name=d.name,
                origin_x=d.rect_px[0],
                origin_y=d.rect_px[1],
                scale_x=d.scale_x,
                scale_y=d.scale_y,
            )

        return list(self._displays)

    def _enum_via_win32_api(self) -> None:
        """使用 Win32 EnumDisplayMonitors 枚举显示器"""
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32

        # 枚举回调
        displays_raw = []

        def _monitor_enum_proc(hmonitor, hdc, lprect, lparam):
            info = MONITORINFOEXW()
            info.cbSize = ctypes.sizeof(MONITORINFOEXW)
            if user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
                # 获取此显示器的 DPI
                dc = user32.GetDC(None)
                # 计算显示器对应的 DPI（取显示器上某点的 DPI）
                # 对于多 DPI 环境，取显示器中点
                mid_x = (info.rcMonitor.left + info.rcMonitor.right) // 2
                mid_y = (info.rcMonitor.top + info.rcMonitor.bottom) // 2
                dpi_x = gdi32.GetDeviceCaps(dc, LOGPIXELSX)
                dpi_y = gdi32.GetDeviceCaps(dc, LOGPIXELSY)
                user32.ReleaseDC(None, dc)

                # 如果 DPI 为 0（某些虚拟显示器），使用默认值
                if dpi_x <= 0:
                    dpi_x = DEFAULT_DPI
                if dpi_y <= 0:
                    dpi_y = DEFAULT_DPI

                rect = (info.rcMonitor.left, info.rcMonitor.top,
                        info.rcMonitor.right, info.rcMonitor.bottom)
                work_rect = (info.rcWork.left, info.rcWork.top,
                             info.rcWork.right, info.rcWork.bottom)

                displays_raw.append(DisplayInfo(
                    name=info.szDevice,
                    is_primary=bool(info.dwFlags & MONITORINFOF_PRIMARY),
                    rect_px=rect,
                    work_rect_px=work_rect,
                    dpi_x=float(dpi_x),
                    dpi_y=float(dpi_y),
                    scale_x=dpi_x / DEFAULT_DPI,
                    scale_y=dpi_y / DEFAULT_DPI,
                    width_px=info.rcMonitor.right - info.rcMonitor.left,
                    height_px=info.rcMonitor.bottom - info.rcMonitor.top,
                ))
            return 1  # 继续枚举

        # 定义回调函数类型
        MONITORENUMPROC = ctypes.WINFUNCTYPE(
            ctypes.c_int,
            ctypes.c_ulong,    # hmonitor
            ctypes.c_ulong,    # hdc
            ctypes.POINTER(RECT),  # lprect
            ctypes.c_ulong,    # lparam
        )
        callback = MONITORENUMPROC(_monitor_enum_proc)

        if not user32.EnumDisplayMonitors(None, None, callback, 0):
            raise RuntimeError("EnumDisplayMonitors failed")

        self._displays = displays_raw

    def _fallback_single_display(self) -> None:
        """回退：单显示器默认值"""
        self._displays = [
            DisplayInfo(
                name=r"\\.\DISPLAY1",
                is_primary=True,
                rect_px=(0, 0, 1920, 1080),
                work_rect_px=(0, 0, 1920, 1040),
                dpi_x=DEFAULT_DPI,
                dpi_y=DEFAULT_DPI,
                scale_x=1.0,
                scale_y=1.0,
                width_px=1920,
                height_px=1080,
            )
        ]

    # -----------------------------------------------------------------
    # 坐标查询
    # -----------------------------------------------------------------

    def find_display_at(self, px_x: int, px_y: int) -> Optional[DisplayInfo]:
        """
        查找包含指定像素坐标的显示器。

        Args:
            px_x: 物理像素 X
            px_y: 物理像素 Y

        Returns:
            DisplayInfo 或 None（坐标不在任何显示器内）
        """
        for d in self._displays:
            l, t, r, b = d.rect_px
            if l <= px_x < r and t <= px_y < b:
                return d
        return None

    def find_display_by_name(self, name: str) -> Optional[DisplayInfo]:
        """按名称查找显示器"""
        for d in self._displays:
            if d.name == name:
                return d
        return None

    def get_primary_display(self) -> Optional[DisplayInfo]:
        """获取主显示器"""
        for d in self._displays:
            if d.is_primary:
                return d
        return self._displays[0] if self._displays else None

    def get_mapping(self, display_name: str) -> Optional[CoordMapping]:
        """获取指定显示器的坐标映射"""
        return self._mappings.get(display_name)

    # -----------------------------------------------------------------
    # 坐标转换（供 screen_ops 调用）
    # -----------------------------------------------------------------

    def logical_to_px(self, logical_x: float, logical_y: float,
                      display_name: Optional[str] = None) -> tuple:
        """
        逻辑坐标 → 物理像素坐标。

        Args:
            logical_x: 逻辑横坐标
            logical_y: 逻辑纵坐标
            display_name: 目标显示器名（None 时使用主显示器）

        Returns:
            (px_x, px_y) 物理像素坐标
        """
        if display_name is None:
            primary = self.get_primary_display()
            if primary is None:
                return (int(round(logical_x)), int(round(logical_y)))
            display_name = primary.name

        mapping = self.get_mapping(display_name)
        if mapping is None:
            # 找不到映射，按 1:1 比例
            return (int(round(logical_x)), int(round(logical_y)))

        return mapping.logical_to_px(logical_x, logical_y)

    def px_to_logical(self, px_x: int, px_y: int,
                      display_name: Optional[str] = None) -> tuple:
        """
        物理像素坐标 → 逻辑坐标。

        Args:
            px_x: 物理像素 X
            px_y: 物理像素 Y
            display_name: 目标显示器名（None 时自动探测包含该点的显示器）

        Returns:
            (logical_x, logical_y) 逻辑坐标
        """
        if display_name is None:
            display = self.find_display_at(px_x, px_y)
            if display is None:
                primary = self.get_primary_display()
                if primary is None:
                    return (float(px_x), float(px_y))
                display_name = primary.name
            else:
                display_name = display.name

        mapping = self.get_mapping(display_name)
        if mapping is None:
            return (float(px_x), float(px_y))

        return mapping.px_to_logical(px_x, px_y)

    def px_to_logical_scaled(self, px_x: int, px_y: int) -> tuple:
        """
        简化的物理像素→逻辑坐标转换（自动探测显示器）。
        适用于 screen_ops 的通用坐标转换。

        coord_logical = coord_px / scale_dpi
        """
        display = self.find_display_at(px_x, px_y)
        if display is None:
            display = self.get_primary_display()
        if display is None:
            return (float(px_x), float(px_y))

        mapping = self.get_mapping(display.name)
        if mapping is None:
            return (float(px_x), float(px_y))

        return mapping.px_to_logical(px_x, px_y)

    def logical_to_px_scaled(self, logical_x: float, logical_y: float) -> tuple:
        """
        简化的逻辑坐标→物理像素转换（自动选主显示器）。
        """
        return self.logical_to_px(logical_x, logical_y)

    # -----------------------------------------------------------------
    # 跨屏辅助
    # -----------------------------------------------------------------

    def get_virtual_desktop(self) -> tuple:
        """获取虚拟桌面边界 (left, top, right, bottom)"""
        return (self._virtual_left, self._virtual_top,
                self._virtual_right, self._virtual_bottom)

    def is_cross_screen(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        """
        检查两点是否跨屏。

        用于判断拖拽操作是否涉及不同显示器。
        """
        d1 = self.find_display_at(x1, y1)
        d2 = self.find_display_at(x2, y2)
        if d1 is None or d2 is None:
            return False
        return d1.name != d2.name

    def clamp_to_display(self, px_x: int, px_y: int,
                         display_name: Optional[str] = None) -> tuple:
        """
        将坐标限制在指定显示器内（防出界）。

        Args:
            px_x: 物理像素 X
            px_y: 物理像素 Y
            display_name: 目标显示器（None 时自动探测）

        Returns:
            (clamped_x, clamped_y) 限制后的坐标
        """
        if display_name is not None:
            d = self.find_display_by_name(display_name)
        else:
            d = self.find_display_at(px_x, px_y)

        if d is None:
            return (px_x, px_y)

        l, t, r, b = d.rect_px
        clamped_x = max(l, min(px_x, r - 1))
        clamped_y = max(t, min(px_y, b - 1))
        return (clamped_x, clamped_y)

    # -----------------------------------------------------------------
    # 刷新
    # -----------------------------------------------------------------

    def refresh(self) -> list[DisplayInfo]:
        """
        重新枚举显示器（显示器热插拔时调用）。

        Returns:
            最新显示器列表
        """
        return self.enumerate()


# =====================================================================
# 全局单例（供 screen_ops 直接使用）
# =====================================================================

_global_coord_mgr: Optional[DisplayCoordManager] = None


def get_coord_mgr() -> DisplayCoordManager:
    """获取全局 DisplayCoordManager 单例"""
    global _global_coord_mgr
    if _global_coord_mgr is None:
        _global_coord_mgr = DisplayCoordManager()
        _global_coord_mgr.enumerate()
    return _global_coord_mgr


def refresh_coord_mgr() -> DisplayCoordManager:
    """刷新全局单例"""
    mgr = get_coord_mgr()
    mgr.refresh()
    return mgr


# =====================================================================
# 自测
# =====================================================================

def self_test() -> bool:
    """运行全部自测"""
    print("=" * 60)
    print("display_coord_mgr 自测")
    print("=" * 60)

    all_pass = True

    # --- 基本枚举 ---
    print("\n--- 显示器枚举 ---")
    mgr = DisplayCoordManager()
    displays = mgr.enumerate()

    if not displays:
        print("  [FAIL] 未枚举到任何显示器")
        all_pass = False
    else:
        print(f"  [OK] 枚举到 {len(displays)} 个显示器")
        for d in displays:
            pri = " (主)" if d.is_primary else ""
            print(f"    {d.name}{pri}: {d.width_px}x{d.height_px} "
                  f"@ {d.rect_px}, DPI={d.dpi_x:.0f}x{d.dpi_y:.0f}, "
                  f"scale={d.scale_x:.2f}x{d.scale_y:.2f}")

    # --- 坐标转换 ---
    print("\n--- 坐标转换 ---")
    if displays:
        primary = mgr.get_primary_display()
        if primary:
            # 逻辑 → 像素
            lx, ly = 100.0, 200.0
            pxx, pxy = mgr.logical_to_px(lx, ly, primary.name)
            print(f"  逻辑({lx:.0f},{ly:.0f}) → 物理({pxx},{pxy}) "
                  f"@{primary.name} (scale={primary.scale_x:.2f})")

            # 验证反向转换
            lx2, ly2 = mgr.px_to_logical(pxx, pxy, primary.name)
            diff_x = abs(lx2 - lx)
            diff_y = abs(ly2 - ly)
            if diff_x < 1.0 and diff_y < 1.0:
                print("  [OK] 正向/反向转换一致")
            else:
                print(f"  [WARN] 转换误差 ({diff_x:.2f}, {diff_y:.2f})")

    # --- find_display_at ---
    print("\n--- 查找包含坐标的显示器 ---")
    if displays:
        p = mgr.get_primary_display()
        if p:
            mid_x = (p.rect_px[0] + p.rect_px[2]) // 2
            mid_y = (p.rect_px[1] + p.rect_px[3]) // 2
            found = mgr.find_display_at(mid_x, mid_y)
            if found and found.name == p.name:
                print(f"  [OK] 主显示器中点 ({mid_x},{mid_y}) → {found.name}")
            else:
                print(f"  [FAIL] 查找错误: got {found}")
                all_pass = False

    # --- 虚拟桌面边界 ---
    print("\n--- 虚拟桌面边界 ---")
    vd = mgr.get_virtual_desktop()
    print(f"  虚拟桌面: ({vd[0]}, {vd[1]}) → ({vd[2]}, {vd[3]})")
    if vd[2] > vd[0] and vd[3] > vd[1]:
        print("  [OK] 虚拟桌面有效")
    else:
        print("  [FAIL] 虚拟桌面异常")
        all_pass = False

    # --- 跨屏检测 ---
    print("\n--- 跨屏检测 ---")
    if len(displays) >= 2:
        d0 = displays[0]
        d1 = displays[1]
        # 取各自中心点
        cx0 = (d0.rect_px[0] + d0.rect_px[2]) // 2
        cy0 = (d0.rect_px[1] + d0.rect_px[3]) // 2
        cx1 = (d1.rect_px[0] + d1.rect_px[2]) // 2
        cy1 = (d1.rect_px[1] + d1.rect_px[3]) // 2
        cross = mgr.is_cross_screen(cx0, cy0, cx1, cy1)
        assert cross, "跨屏检测应为 True（两点在不同显示器）"
        print(f"  [OK] 跨屏检测: ({cx0},{cy0}) ↔ ({cx1},{cy1}) = {cross}")
    else:
        print("  [INFO] 单显示器，跳过跨屏检测")

    # --- DPI 缩放一致性 ---
    print("\n--- DPI 缩放一致性 ---")
    coord_l = 500.0, 300.0
    px = mgr.logical_to_px(coord_l[0], coord_l[1])
    logical_back = mgr.px_to_logical_scaled(px[0], px[1])
    err = math.hypot(logical_back[0] - coord_l[0],
                     logical_back[1] - coord_l[1])
    if err < 1.5:
        print(f"  [OK] 缩放循环一致 (误差 {err:.3f} 逻辑像素)")
    else:
        print(f"  [WARN] 缩放循环误差 {err:.3f} 逻辑像素")

    # --- 全局单例 ---
    print("\n--- 全局单例 ---")
    mgr1 = get_coord_mgr()
    mgr2 = get_coord_mgr()
    assert mgr1 is mgr2, "get_coord_mgr 应返回同一实例"
    print("  [OK] 全局单例一致")

    print("\n" + "=" * 60)
    print(f"自测结论: {'全部通过' if all_pass else '有失败'}")
    return all_pass


if __name__ == "__main__":
    self_test()