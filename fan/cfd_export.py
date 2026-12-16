"""真实 CFD 接口：生成可运行的 OpenFOAM 案例（snappyHexMesh 网格化叶片 STL）
与 ANSYS CFX/Workbench 导入指南。

纯 numpy + 标准库实现，不调用任何 OpenFOAM 命令（仅在目标机器上由用户运行）。
- export_openfoam_case(fan, case_dir, ...) -> case_dir
   生成一个基于 simpleFoam + snappyHexMesh 的稳态 MRF 可扩展案例模板：
   constant/transportProperties、constant/turbulenceProperties、
   system/{controlDict,fvSchemes,fvSolution,blockMeshDict,snappyHexMeshDict,decomposeParDict}、
   constant/triSurface/fan_blade.stl（**单位米**，OpenFOAM 约定）、0/ 初始场、
   Allrun 脚本与 README.md。
- export_cfx_guide(fan, filename) -> filename
   生成 Markdown 指南：STP/STL 导入 ANSYS CFX/Workbench 的步骤。

单位：OpenFOAM 全程使用 SI（米）；叶片 STL 由 build_mesh 直接以米写出
（与 step_export.export_stl 的毫米输出区分开，避免 snappyHexMesh 尺寸错 1000 倍）。
"""
from __future__ import annotations

import math
import os

import numpy as np

from .core import FanSpec, Blade3D, MU_AIR, RHO_AIR

__all__ = ["export_openfoam_case", "export_cfx_guide"]


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _foam_header(obj: str, cls: str = "dictionary") -> str:
    return (
        "/*--------------------------------*- C++ -*----------------------------------*\\\n"
        "| =========                 |                                                 |\n"
        "| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |\n"
        "|  \\\\    /   O peration     | Version:  8                                     |\n"
        "|   \\\\  /    A nd           | Website:  www.openfoam.org                      |\n"
        "|    \\\\/     M anipulation  |                                                 |\n"
        "\\*---------------------------------------------------------------------------*/\n"
        "FoamFile\n"
        "{\n"
        "    version     2.0;\n"
        "    format      ascii;\n"
        f"    class       {cls};\n"
        f"    object      {obj};\n"
        "}\n"
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n"
    )


def _write_stl_meters(blade3d: Blade3D, filename: str) -> str:
    """以**米**为单位写出封闭、定向的叶片 STL（OpenFOAM/snappy 约定单位）。

    复用 step_export.build_mesh 的 watertight 网格（verts 为米），不乘 1000。
    """
    from .step_export import build_mesh
    verts, faces = build_mesh(blade3d)
    lines = ["solid fan_blade"]
    for a, b, c in faces:
        p0, p1, p2 = verts[a], verts[b], verts[c]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        n = n / nn if nn > 1e-12 else np.array([0.0, 0.0, 0.0])
        lines.append(f"  facet normal {n[0]:.7g} {n[1]:.7g} {n[2]:.7g}")
        lines.append("    outer loop")
        for p in (p0, p1, p2):
            lines.append(f"      vertex {p[0]:.7g} {p[1]:.7g} {p[2]:.7g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid fan_blade")
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return filename


def _domain(fan: FanSpec):
    """背景包围盒几何尺寸（米）：返回 (half, z_lo, z_hi, location)。"""
    r2 = fan.outer_diameter / 2.0
    b = max(fan.blade_width, 1e-4)
    half = r2 * 1.6 + 0.01            # 径向：叶尖外留 60% + 缓冲
    z_margin = max(b * 2.0, 0.03)     # 轴向：上下各留 2 倍叶宽（至少 3 cm）
    z_lo = -z_margin
    z_hi = b + z_margin
    location = (0.9 * half, 0.0, 0.5 * (z_lo + z_hi))
    return half, z_lo, z_hi, location


# ---------------------------------------------------------------------------
# constant/ 与 system/ 模板
# ---------------------------------------------------------------------------
def _transport_properties() -> str:
    nu = MU_AIR / RHO_AIR
    return _foam_header("transportProperties") + (
        "// 空气（20°C）：nu = mu / rho\n"
        f"nu              nu [0 2 -1 0 0 0 0] {nu:.6g};\n\n"
    )


def _turbulence_properties() -> str:
    return _foam_header("turbulenceProperties") + (
        "simulationType  RAS;\n\n"
        "RAS\n"
        "{\n"
        "    // 可选：kEpsilon / kOmega / kOmegaSST\n"
        "    RASModel        kOmegaSST;\n\n"
        "    turbulence      on;\n"
        "    printCoeffs     on;\n"
        "}\n\n"
    )


def _control_dict() -> str:
    return _foam_header("controlDict") + (
        "application     simpleFoam;\n\n"
        "startFrom       startTime;\n"
        "startTime       0;\n"
        "stopAt          endTime;\n"
        "endTime         2000;\n"
        "deltaT          1;\n\n"
        "writeControl    timeStep;\n"
        "writeInterval   200;\n"
        "purgeWrite      0;\n"
        "writeFormat     ascii;\n"
        "writePrecision  6;\n"
        "writeCompression off;\n"
        "timeFormat      general;\n"
        "timePrecision   6;\n"
        "runTimeModifiable true;\n\n"
        "functions\n"
        "{\n"
        "    // 此处可添加 forces / fieldAverage / probes 等后处理函数对象\n"
        "}\n\n"
    )


def _fv_schemes() -> str:
    return _foam_header("fvSchemes") + (
        "ddtSchemes\n"
        "{\n"
        "    default         steadyState;\n"
        "}\n\n"
        "gradSchemes\n"
        "{\n"
        "    default         Gauss linear;\n"
        "}\n\n"
        "divSchemes\n"
        "{\n"
        "    default         none;\n"
        "    div(phi,U)      bounded Gauss linearUpwind grad(U);\n"
        "    div(phi,k)      bounded Gauss upwind;\n"
        "    div(phi,omega)  bounded Gauss upwind;\n"
        "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n"
        "}\n\n"
        "laplacianSchemes\n"
        "{\n"
        "    default         Gauss linear corrected;\n"
        "}\n\n"
        "interpolationSchemes\n"
        "{\n"
        "    default         linear;\n"
        "}\n\n"
        "snGradSchemes\n"
        "{\n"
        "    default         corrected;\n"
        "}\n\n"
        "wallDist\n"
        "{\n"
        "    method          meshWave;\n"
        "}\n\n"
    )


def _fv_solution() -> str:
    return _foam_header("fvSolution") + (
        "solvers\n"
        "{\n"
        "    p\n"
        "    {\n"
        "        solver          GAMG;\n"
        "        smoother        GaussSeidel;\n"
        "        tolerance       1e-7;\n"
        "        relTol          0.01;\n"
        "    }\n\n"
        "    U\n"
        "    {\n"
        "        solver          smoothSolver;\n"
        "        smoother        GaussSeidel;\n"
        "        tolerance       1e-7;\n"
        "        relTol          0.1;\n"
        "    }\n\n"
        "    k\n"
        "    {\n"
        "        solver          smoothSolver;\n"
        "        smoother        GaussSeidel;\n"
        "        tolerance       1e-7;\n"
        "        relTol          0.1;\n"
        "    }\n\n"
        "    omega\n"
        "    {\n"
        "        solver          smoothSolver;\n"
        "        smoother        GaussSeidel;\n"
        "        tolerance       1e-7;\n"
        "        relTol          0.1;\n"
        "    }\n"
        "}\n\n"
        "SIMPLE\n"
        "{\n"
        "    nNonOrthogonalCorrectors 1;\n"
        "    consistent      yes;\n\n"
        "    residualControl\n"
        "    {\n"
        "        p               1e-4;\n"
        "        U               1e-4;\n"
        "        \"(k|omega)\"     1e-4;\n"
        "    }\n"
        "}\n\n"
        "relaxationFactors\n"
        "{\n"
        "    fields\n"
        "    {\n"
        "        p               0.3;\n"
        "    }\n"
        "    equations\n"
        "    {\n"
        "        U               0.7;\n"
        "        k               0.7;\n"
        "        omega           0.7;\n"
        "    }\n"
        "}\n\n"
    )


def _block_mesh_dict(fan: FanSpec) -> str:
    half, z_lo, z_hi, _ = _domain(fan)
    x0, x1 = -half, half
    y0, y1 = -half, half
    z0, z1 = z_lo, z_hi
    v = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    verts = "\n".join(f"    ({px:.7g} {py:.7g} {pz:.7g})" for px, py, pz in v)
    return _foam_header("blockMeshDict") + (
        "// 背景六面体网格，包围整个叶轮；单位：米\n"
        "convertToMeters 1;\n\n"
        "vertices\n"
        "(\n"
        f"{verts}\n"
        ");\n\n"
        "blocks\n"
        "(\n"
        "    hex (0 1 2 3 4 5 6 7) (24 24 12) simpleGrading (1 1 1)\n"
        ");\n\n"
        "edges\n"
        "(\n"
        ");\n\n"
        "boundary\n"
        "(\n"
        "    inlet\n"
        "    {\n"
        "        type patch;\n"
        "        faces\n"
        "        (\n"
        "            (0 4 7 3)\n"
        "        );\n"
        "    }\n"
        "    outlet\n"
        "    {\n"
        "        type patch;\n"
        "        faces\n"
        "        (\n"
        "            (2 6 5 1)\n"
        "        );\n"
        "    }\n"
        "    front\n"
        "    {\n"
        "        type symmetryPlane;\n"
        "        faces\n"
        "        (\n"
        "            (1 5 4 0)\n"
        "        );\n"
        "    }\n"
        "    back\n"
        "    {\n"
        "        type symmetryPlane;\n"
        "        faces\n"
        "        (\n"
        "            (3 7 6 2)\n"
        "        );\n"
        "    }\n"
        "    top\n"
        "    {\n"
        "        type wall;\n"
        "        faces\n"
        "        (\n"
        "            (4 5 6 7)\n"
        "        );\n"
        "    }\n"
        "    bottom\n"
        "    {\n"
        "        type wall;\n"
        "        faces\n"
        "        (\n"
        "            (0 3 2 1)\n"
        "        );\n"
        "    }\n"
        ");\n\n"
        "// 如需 MRF 旋转域：把 front/back 改为 type wall，并在 snappyHexMeshDict 里用\n"
        "// refinementRegions 建立 rotor 单元域(cellZone)，再在 system/fvOptions 加 MRFSource。\n"
        "// 详见 README.md。\n\n"
    )


def _snappy_dict(fan: FanSpec) -> str:
    half, z_lo, z_hi, location = _domain(fan)
    return _foam_header("snappyHexMeshDict") + (
        "// 用 constant/triSurface/fan_blade.stl 对叶片做 snappy 网格\n"
        "castellatedMesh true;\n"
        "snap            true;\n"
        "addLayers       false;   // 叶片较薄，先关闭附面层；需要时见 README\n\n"
        "geometry\n"
        "{\n"
        "    fan_blade.stl\n"
        "    {\n"
        "        type triSurfaceMesh;\n"
        "        name fan_blade;\n"
        "    }\n"
        "};\n\n"
        "castellatedMeshControls\n"
        "{\n"
        "    maxLocalCells   100000;\n"
        "    maxGlobalCells  2000000;\n"
        "    minRefinementCells 0;\n"
        "    maxLoadUnbalance 0.10;\n"
        "    nCellsBetweenLevels 1;\n\n"
        "    features\n"
        "    (\n"
        "        {\n"
        "            file \"constant/triSurface/fan_blade.eMesh\";\n"
        "            level 2;\n"
        "        }\n"
        "    );\n\n"
        "    refinementSurfaces\n"
        "    {\n"
        "        fan_blade\n"
        "        {\n"
        "            level (2 2);\n"
        "        }\n"
        "    }\n\n"
        "    resolveFeatureAngle 30;\n\n"
        "    // 位于流体域内、叶片体外的点，决定保留哪一侧网格\n"
        f"    locationInMesh ({location[0]:.7g} {location[1]:.7g} {location[2]:.7g});\n"
        "}\n\n"
        "snapControls\n"
        "{\n"
        "    nSmoothPatch 3;\n"
        "    tolerance 2.0;\n"
        "    nSolveIter 30;\n"
        "    nRelaxIter 5;\n"
        "}\n\n"
        "addLayersControls\n"
        "{\n"
        "    relativeSizes true;\n"
        "    layers\n"
        "    {\n"
        "        fan_blade\n"
        "        {\n"
        "            nSurfaceLayers 1;\n"
        "        }\n"
        "    }\n"
        "    expansionRatio 1.3;\n"
        "    finalLayerThickness 0.3;\n"
        "    minThickness 1e-6;\n"
        "    nGrow 0;\n"
        "    featureAngle 60;\n"
        "    nRelaxIter 5;\n"
        "    nSmoothSurfaceNormals 1;\n"
        "    nSmoothNormals 3;\n"
        "    nSmoothThickness 10;\n"
        "    maxFaceThicknessRatio 0.5;\n"
        "    maxThicknessToMediumRatio 0.3;\n"
        "    minMedianAxisAngle 90;\n"
        "    nBufferCellsNoExtrude 0;\n"
        "    nLayerIter 50;\n"
        "}\n\n"
        "meshQualityControls\n"
        "{\n"
        "    maxNonOrtho 65;\n"
        "    maxBoundarySkewness 20;\n"
        "    maxInternalSkewness 4;\n"
        "    maxConcave 80;\n"
        "    minVol 1e-13;\n"
        "    minTetQuality 1e-9;\n"
        "    minArea -1;\n"
        "    minTwist 0.05;\n"
        "    minDeterminant 0.001;\n"
        "    minFaceWeight 0.05;\n"
        "    minVolRatio 0.01;\n"
        "    minTriangleTwist -1;\n"
        "    nSmoothScale 4;\n"
        "    errorReduction 0.75;\n"
        "}\n\n"
    )


def _decompose_dict() -> str:
    return _foam_header("decomposeParDict") + (
        "numberOfSubdomains 4;\n"
        "method          simple;\n\n"
        "simpleCoeffs\n"
        "{\n"
        "    n               (2 2 1);\n"
        "    delta           0.001;\n"
        "}\n\n"
        "// method scotch;\n"
        "// scotchCoeffs {}\n\n"
    )


# ---------------------------------------------------------------------------
# 0/ 初始场（与 blockMesh 的 6 个边界匹配；snappy 生成的 fan_blade 壁面边界条件
# 见 README.md 中的“snappy 后需补充的边界条件”）。
# ---------------------------------------------------------------------------
def _field_file(obj: str, dims: str, internal: str, boundary: str) -> str:
    return _foam_header(obj, "volScalarField" if obj in ("p", "k", "omega", "nut") else "volVectorField") + (
        f"dimensions      {dims};\n\n"
        f"internalField   uniform {internal};\n\n"
        "boundaryField\n"
        "{\n"
        f"{boundary}"
        "}\n\n"
    )


def _u_field() -> str:
    b = (
        "    inlet\n"
        "    {\n"
        "        type            fixedValue;\n"
        "        value           uniform (0 0 0);\n"
        "    }\n"
        "    outlet\n"
        "    {\n"
        "        type            zeroGradient;\n"
        "    }\n"
        "    front\n"
        "    {\n"
        "        type            symmetryPlane;\n"
        "    }\n"
        "    back\n"
        "    {\n"
        "        type            symmetryPlane;\n"
        "    }\n"
        "    top\n"
        "    {\n"
        "        type            noSlip;\n"
        "    }\n"
        "    bottom\n"
        "    {\n"
        "        type            noSlip;\n"
        "    }\n"
    )
    return _field_file("U", "[0 1 -1 0 0 0 0]", "(0 0 0)", b)


def _p_field() -> str:
    b = (
        "    inlet\n"
        "    {\n"
        "        type            zeroGradient;\n"
        "    }\n"
        "    outlet\n"
        "    {\n"
        "        type            fixedValue;\n"
        "        value           uniform 0;\n"
        "    }\n"
        "    front\n"
        "    {\n"
        "        type            symmetryPlane;\n"
        "    }\n"
        "    back\n"
        "    {\n"
        "        type            symmetryPlane;\n"
        "    }\n"
        "    top\n"
        "    {\n"
        "        type            zeroGradient;\n"
        "    }\n"
        "    bottom\n"
        "    {\n"
        "        type            zeroGradient;\n"
        "    }\n"
    )
    return _field_file("p", "[0 2 -2 0 0 0 0]", "0", b)


def _turb_field(obj: str, dims: str, internal: str) -> str:
    wall = (
        "        type            kqRWallFunction;\n" if obj == "k" else
        "        type            omegaWallFunction;\n" if obj == "omega" else
        "        type            nutkWallFunction;\n"
    )
    b = (
        "    inlet\n"
        "    {\n"
        "        type            fixedValue;\n"
        f"        value           uniform {internal};\n"
        "    }\n"
        "    outlet\n"
        "    {\n"
        "        type            zeroGradient;\n"
        "    }\n"
        "    front\n"
        "    {\n"
        "        type            symmetryPlane;\n"
        "    }\n"
        "    back\n"
        "    {\n"
        "        type            symmetryPlane;\n"
        "    }\n"
        "    top\n"
        "    {\n"
        f"{wall}"
        "        value           uniform 0;\n"
        "    }\n"
        "    bottom\n"
        "    {\n"
        f"{wall}"
        "        value           uniform 0;\n"
        "    }\n"
    )
    return _field_file(obj, dims, internal, b)


def _allrun(fan: FanSpec, rpm: float) -> str:
    r2 = fan.outer_diameter / 2.0
    omega = rpm * 2.0 * math.pi / 60.0
    return (
        "#!/bin/sh\n"
        "# 离心风扇 OpenFOAM 案例运行脚本（blockMesh -> snappy -> decompose -> simpleFoam）\n"
        "# 在装有 OpenFOAM 的机器上运行：  ./Allrun\n"
        "cd \"$(dirname \"$0\")\" || exit 1\n"
        "set -e\n\n"
        "echo \"==> [1/6] blockMesh (背景网格)\"\n"
        "blockMesh > log.blockMesh 2>&1\n\n"
        "echo \"==> [2/6] surfaceFeatureExtract (叶片边缘特征，供 snappy 捕捉)\"\n"
        "# 若失败(某些版本无此命令)不影响主流程，继续执行\n"
        "surfaceFeatureExtract -includedAngle 150 constant/triSurface/fan_blade.stl fan_blade \\\n"
        "    > log.surfaceFeatureExtract 2>&1 || echo \"  (surfaceFeatureExtract 跳过)\"\n\n"
        "echo \"==> [3/6] snappyHexMesh (对叶片 STL 做贴体网格)\"\n"
        "snappyHexMesh -overwrite > log.snappyHexMesh 2>&1\n\n"
        "echo \"==> [4/6] decomposePar (并行分块)\"\n"
        "decomposePar > log.decomposePar 2>&1\n\n"
        "echo \"==> [5/6] simpleFoam (稳态求解)\"\n"
        "foamJob -parallel simpleFoam\n\n"
        "echo \"==> [6/6] reconstructPar (合并分块结果)\"\n"
        "reconstructPar > log.reconstructPar 2>&1\n\n"
        "echo \"完成。用 paraFoam 查看，或用 postProcess -func 'forces' 读取叶片受力。\"\n\n"
        "# ---------------------------------------------------------------------------\n"
        "# 旋转边界 / MRF（多参考系）修改提示：\n"
        "#   1) 在 system/snappyHexMeshDict 的 refinementRegions 里建立旋转域 cellZone：\n"
        "#        refinementRegions\n"
        "#        {\n"
        "#            rotor\n"
        "#            {\n"
        "#                mode inside;\n"
        "#                levels ((1E15 1));\n"
        "#                cellZone rotor;\n"
        "#            }\n"
        "#        }\n"
        "#      并用 topoSet 定义 rotor 包围体(如 cylinderToCell，半径 r2 内)。\n"
        "#   2) 在 system/fvOptions 中启用 MRFSource：\n"
        "#        MRF1\n"
        "#        {\n"
        "#            type            MRFSource;\n"
        "#            active          true;\n"
        "#            selectionMode   cellZone;\n"
        "#            cellZone        rotor;\n"
        "#            nonRotatingPatches ();\n"
        "#            origin          (0 0 0);\n"
        "#            axis            (0 0 1);\n"
        f"#            omega           {omega:.6g};   // {rpm} rpm\n"
        "#        }\n"
        "#   3) 叶片壁面 fan_blade 相对旋转域保持 noSlip(默认随 MRF 旋转)。\n"
        "#   4) 若做非稳态滑移网格，改用 pimpleFoam + AMI(cyclicAMI)，并在 controlDict\n"
        "#      把 application 改为 pimpleFoam、ddtSchemes 改为 Euler。\n"
        "# ---------------------------------------------------------------------------\n"
    )


def _fv_options() -> str:
    return _foam_header("fvOptions") + (
        "// MRF 旋转域模板（默认全部注释掉，见 README.md / Allrun 注释启用）。\n"
        "/*\n"
        "MRF1\n"
        "{\n"
        "    type            MRFSource;\n"
        "    active          true;\n"
        "    selectionMode   cellZone;\n"
        "    cellZone        rotor;\n"
        "    nonRotatingPatches ();\n"
        "    origin          (0 0 0);\n"
        "    axis            (0 0 1);\n"
        "    omega           314.159;   // = rpm * pi / 30\n"
        "}\n"
        "*/\n\n"
    )


def _readme(fan: FanSpec, rpm: float) -> str:
    nu = MU_AIR / RHO_AIR
    r2 = fan.outer_diameter / 2.0
    return (
        "# 离心风扇 OpenFOAM 案例（snappyHexMesh + simpleFoam 模板）\n\n"
        "本目录是一个**接口/模板**：在装有 OpenFOAM（建议 v8/v2006 系列）的机器上运行\n"
        "`./Allrun` 即可完成 背景网格 → snappy 贴体网格 → 并行分解 → 稳态求解 → 合并 的完整流程。\n\n"
        "## 目录结构\n\n"
        "```\n"
        "case/\n"
        "├── constant/\n"
        "│   ├── transportProperties      # 空气 nu = mu/rho\n"
        "│   ├── turbulenceProperties    # RAS kOmegaSST\n"
        "│   └── triSurface/\n"
        "│       └── fan_blade.stl       # 叶片 STL（单位：米）\n"
        "├── system/\n"
        "│   ├── controlDict             # simpleFoam 稳态控制\n"
        "│   ├── fvSchemes / fvSolution\n"
        "│   ├── blockMeshDict           # 背景六面体包围盒\n"
        "│   ├── snappyHexMeshDict      # 读取 STL 做 snappy 网格\n"
        "│   ├── decomposeParDict        # 并行分块\n"
        "│   └── fvOptions               # MRF 旋转域模板（默认注释）\n"
        "├── 0/                          # U / p / k / omega / nut 初始场\n"
        "├── Allrun                      # 一键运行脚本\n"
        "└── README.md\n"
        "```\n\n"
        f"## 几何参数（本案例）\n\n"
        f"- 外径 D2 = {fan.outer_diameter:.6g} m，内径 D1 = {fan.inner_diameter:.6g} m\n"
        f"- 叶宽 b = {fan.blade_width:.6g} m，叶片数 Z = {int(fan.blade_count)}\n"
        f"- 进口角 β1 = {fan.inlet_angle:.6g}°，出口角 β2 = {fan.outlet_angle:.6g}°\n"
        f"- 叶片厚度 t = {fan.blade_thickness:.6g} m，扭转角 = {fan.twist_angle:.6g}°\n"
        f"- 空气：nu = {nu:.6g} m²/s（mu={MU_AIR:.3g} Pa·s, rho={RHO_AIR:.3g} kg/m³）\n\n"
        "## 运行\n\n"
        "```bash\n"
        "cd <case_dir>\n"
        "./Allrun\n"
        "```\n\n"
        "若机器核数较少，可把 `system/decomposeParDict` 的 `numberOfSubdomains` 改小，\n"
        "或直接注释掉 `decomposePar` / `reconstructPar` 两行改为串行 `simpleFoam`。\n\n"
        "## 边界条件\n\n"
        "| 边界 | 类型 | U | p | k/omega/nut |\n"
        "|------|------|-----|-----|-----|\n"
        "| inlet | patch | fixedValue (0 0 0) | zeroGradient | fixedValue |\n"
        "| outlet | patch | zeroGradient | fixedValue 0 | zeroGradient |\n"
        "| front/back | symmetryPlane | symmetryPlane | symmetryPlane | symmetryPlane |\n"
        "| top/bottom | wall | noSlip | zeroGradient | wallFunction |\n"
        "| fan_blade | wall | noSlip (0 0 0) | zeroGradient | wallFunction |\n\n"
        "> **注意**：`fan_blade` 壁面是 snappyHexMesh 依据 STL 新建的边界，运行完 snappy 后\n"
        "> 需要把下面的边界条件补进 `0/` 的 U / p / k / omega / nut（OpenFOAM 会把新边界\n"
        "> 默认写成 `calculated`/`empty`，直接求解会报错或结果错误）：\n\n"
        "```cpp\n"
        "fan_blade\n"
        "{\n"
        "    type    noSlip;            // U\n"
        "}\n"
        "// p：type zeroGradient;\n"
        "// k：type kqRWallFunction; value uniform 0;\n"
        "// omega：type omegaWallFunction; value uniform 0;\n"
        "// nut：type nutkWallFunction; value uniform 0;\n"
        "```\n\n"
        "## 接入真实仿真（把“模板”变成“真实算例”）\n\n"
        "1. **流量/压差**：入口 inlet 由 fixedValue 速度改为 `flowRateInletVelocity`\n"
        "   （配合 `phi` 的 `flowRate`），出口 outlet 压力设为设计静压；或在入口给定总压。\n"
        "2. **旋转（MRF）**：按 `Allrun` 底部注释与 `system/fvOptions` 启用 `MRFSource`，\n"
        f"   转速 {rpm} rpm 对应 omega = {rpm * math.pi / 30:.6g} rad/s。先用 topoSet 建 rotor 域。\n"
        "3. **网格无关性**：逐步提高 blockMesh 单元数（如 40×40×20）与 snappy\n"
        "   `level (3 3)`，并用 `checkMesh` 检查质量。\n"
        "4. **后处理**：`postProcess -func forces` 输出叶片升阻力；`paraFoam` 查看压力/速度场。\n"
        "5. **非稳态/噪声**：把 application 换成 `pimpleFoam`，ddtSchemes 用 `Euler`，\n"
        "   配合滑移网格/AMI 做瞬态 URANS，再接入声学求解（如 Curle 类比）。\n\n"
        "## 版本说明\n\n"
        "- OpenFOAM v1712~v2006：`constant/turbulenceProperties` 使用 `simulationType RAS`。\n"
        "- OpenFOAM v2012 及更新：湍流参数被拆分到 `constant/momentumTransport` 与\n"
        "  `constant/physicalProperties`，请据此迁移（把本模板的 `turbulenceProperties`\n"
        "  内容放入 `momentumTransport`，`transportProperties` 的 `nu` 放入 `physicalProperties`）。\n\n"
    )


# ---------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------
def export_openfoam_case(fan: FanSpec, case_dir: str, n_span: int = 5,
                         n_points: int = 81, rpm: float = 3000.0) -> str:
    """生成可运行的 OpenFOAM 案例目录并返回 case_dir。

    目录包含 constant/、system/、0/、constant/triSurface/fan_blade.stl（米）、
    Allrun 脚本与 README.md。
    """
    from .geometry import build_blade_3d
    b3d = build_blade_3d(fan, n_span=n_span, n_points=n_points)

    os.makedirs(case_dir, exist_ok=True)
    const = os.path.join(case_dir, "constant")
    tri = os.path.join(const, "triSurface")
    sysd = os.path.join(case_dir, "system")
    zero = os.path.join(case_dir, "0")
    for d in (const, tri, sysd, zero):
        os.makedirs(d, exist_ok=True)

    _write_stl_meters(b3d, os.path.join(tri, "fan_blade.stl"))

    files = {
        os.path.join(const, "transportProperties"): _transport_properties(),
        os.path.join(const, "turbulenceProperties"): _turbulence_properties(),
        os.path.join(sysd, "controlDict"): _control_dict(),
        os.path.join(sysd, "fvSchemes"): _fv_schemes(),
        os.path.join(sysd, "fvSolution"): _fv_solution(),
        os.path.join(sysd, "blockMeshDict"): _block_mesh_dict(fan),
        os.path.join(sysd, "snappyHexMeshDict"): _snappy_dict(fan),
        os.path.join(sysd, "decomposeParDict"): _decompose_dict(),
        os.path.join(sysd, "fvOptions"): _fv_options(),
        os.path.join(zero, "U"): _u_field(),
        os.path.join(zero, "p"): _p_field(),
        os.path.join(zero, "k"): _turb_field("k", "[0 2 -2 0 0 0 0]", "0.01"),
        os.path.join(zero, "omega"): _turb_field("omega", "[0 0 -1 0 0 0 0]", "100"),
        os.path.join(zero, "nut"): _turb_field("nut", "[0 2 -1 0 0 0 0]", "0"),
        os.path.join(case_dir, "Allrun"): _allrun(fan, rpm),
        os.path.join(case_dir, "README.md"): _readme(fan, rpm),
    }
    for path, content in files.items():
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    # Allrun 需要可执行权限（Windows 上仅尝试，失败忽略）
    allrun = os.path.join(case_dir, "Allrun")
    try:
        os.chmod(allrun, 0o755)
    except OSError:
        pass

    return case_dir


def export_cfx_guide(fan: FanSpec, filename: str, rpm: float = 3000.0) -> str:
    """生成 ANSYS CFX/Workbench 导入指南（Markdown）并返回 filename。"""
    r2 = fan.outer_diameter / 2.0
    omega = rpm * 2.0 * math.pi / 60.0
    text = (
        "# 离心风扇叶片：ANSYS CFX / Workbench 导入指南\n\n"
        "本指南说明把叶片几何（STP/STL）导入 ANSYS CFX 完成旋转机械 CFD 的标准步骤。\n"
        "叶片 CAD 可用本项目的 `fan/step_export.py` 导出 `.stp`（AP214 曲面壳）或 `.stl`。\n\n"
        f"## 几何参数\n\n"
        f"- 外径 D2 = {fan.outer_diameter:.6g} m，内径 D1 = {fan.inner_diameter:.6g} m\n"
        f"- 叶宽 b = {fan.blade_width:.6g} m，叶片数 Z = {int(fan.blade_count)}\n"
        f"- 进口角 β1 = {fan.inlet_angle:.6g}°，出口角 β2 = {fan.outlet_angle:.6g}°\n"
        f"- 叶片厚度 t = {fan.blade_thickness:.6g} m，扭转角 = {fan.twist_angle:.6g}°\n"
        f"- 设计转速 n = {rpm} rpm（omega = {omega:.6g} rad/s）\n\n"
        "## 1. 几何导入\n\n"
        "1. 启动 **Workbench**，拖入 **Geometry** → **Mesh** → **CFX**（或 **TurboGrid**）。\n"
        "2. 右键 Geometry → Import Geometry，选择 `fan_blade.stp`（推荐，保留精确曲面）\n"
        "   或 `fan_blade.stl`（STL 为三角面片，适合快速检查）。\n"
        "3. 用 **DesignModeler / SpaceClaim** 补建旋转域：\n"
        "   - 外接圆柱半径取 `1.3 × D2/2`（本例约 "
        f"{1.3 * r2:.6g} m）；\n"
        "   - 轴向长度取 `3 × b`（本例约 "
        f"{max(3 * fan.blade_width, 0.02):.6g} m）；\n"
        "   - 用 Enclosure/Boolean 抽出**流体域**（叶片为固体，从流体域中减去）。\n"
        "4. 若做整周计算，把单叶片绕轴复制 `Z` 份（Rotate/Pattern，角度 360°/Z）。\n\n"
        "## 2. 网格设置（Mesh / TurboGrid）\n\n"
        "- 优先用 **TurboGrid** 生成结构化六面体网格（对单通道，需几何为周期性）。\n"
        "- 或 **Mesh** 模块：全局尺寸 `0.005 m` 量级，叶片表面 **Inflation** 5~10 层、\n"
        "  首层高度满足 y+ ≈ 1（SST 模型）或 30~300（壁面函数），增长率 1.2。\n"
        "- 命名选择（Named Selection）务必包含：\n"
        "  `INLET`（入口）、`OUTLET`（出口）、`BLADE`（叶片壁面）、`HUB`/`SHROUD`、\n"
        "  周期面 `PER1`/`PER2`（若单通道）或外场 `OPENING`。\n\n"
        "## 3. CFX-Pre 设置\n\n"
        "1. **Analysis Type**：稳态，`Frozen Rotor`（或瞬态 `Transient Rotor Stator`）。\n"
        "2. **Domain（旋转域）**：\n"
        "   - 选流体域为 **Rotating**，`Domain Motion = Rotating`；\n"
        f"   - Angular Velocity = `{omega:.6g} rad/s`（= {rpm} rpm），绕 Z 轴；\n"
        "   - 若单通道，`Rotational Periodicity` 设为 ON（周期面 PER1/PER2）。\n"
        "3. **材料**：Air at 25 °C（或 Ideal Gas，密度/粘度见上）。\n"
        "4. **边界条件**：\n"
        "   - INLET：`Mass Flow Rate` 或 `Total Pressure`（例如设计流量对应入口速度）；\n"
        "   - OUTLET：`Static Pressure = 0 Pa`（或设计静压）；\n"
        "   - BLADE：`No Slip Wall`（随旋转域自动为旋转壁面）；\n"
        "   - HUB/SHROUD：No Slip Wall（定子部分设 Absolute/Stationary）；\n"
        "   - PER1/PER2：`Rotational Periodicity`；外场用 `Opening`（P=0）。\n"
        "5. **Turbulence**：`Shear Stress Transport`（SST）。\n"
        "6. **Solver Control**：High Resolution 对流格式，残差 1e-4~1e-5，\n"
        "   物理时间步/伪时间步自启动。\n\n"
        "## 4. 求解与后处理\n\n"
        "- 监视入口/出口压差、扭矩、效率收敛。\n"
        "- CFX-Post 输出：叶片表面压力云图、流线、静压升、轴功率/扭矩。\n"
        "- 与一维设计（fan/performance.py）对比，标定模型系数。\n\n"
        "## 5. 单位提醒\n\n"
        "本项目的 STP/STL 导出默认单位为**毫米(mm)**；ANSYS 导入时确认几何单位为 mm，\n"
        "或导入后统一缩放为米(m)与 CFX 的 SI 设置一致。\n"
    )
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        f.write(text)
    return filename
