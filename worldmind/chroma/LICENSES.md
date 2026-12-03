# 依赖与许可清单

本文件记录原验收环境中的依赖、版本和许可证。当前安装命令见 [整合工作台](../../README.md#整合工作台)。场景的几何体和材质由项目代码生成。

| 依赖 | 锁定版本 | 许可证 | 用途 | 来源 |
|---|---|---|---|---|
| numpy | 1.26.4 | BSD-3-Clause | 随机数与坐标数组 | 公共 PyPI |
| scipy | 1.16.3 | BSD-3-Clause | 已装基线（本程序不直接调用） | 公共 PyPI |
| matplotlib | 3.7.2 | PSF-based | 已装基线（本程序不直接调用） | 公共 PyPI |
| pandas | 2.3.3 | BSD-3-Clause | 已装基线（本程序不直接调用） | 公共 PyPI |
| Pillow | 12.2.0 | HPND | 看板 JPEG 编码和 GIF 处理 | 公共 PyPI |
| gymnasium | 1.3.0 | MIT | 已装基线（本程序不直接调用） | 公共 PyPI |
| torch | 2.7.1+cu118 | BSD-3-Clause | 已装基线（本程序不直接调用） | PyTorch 官方 |
| opencv-contrib-python | 4.13.0.92 | Apache-2.0 | 原验收环境中的 OpenCV 包。环境中有此包时，程序启动时检查版本 | 公共 PyPI |
| mujoco | 4.0.1 | Apache-2.0 | 仿真引擎与离屏渲染 | 公共 PyPI |
| trimesh | 5.2.2 | MIT | 原验收环境中的几何处理包。启动日志仅读取安装版本 | 公共 PyPI |
| imageio | 2.38.2 | BSD-2-Clause | GIF 编码 | 公共 PyPI |

当前运行环境的依赖见 [主工程依赖清单](../../requirements.txt)。
