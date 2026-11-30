# check2 —— 物理验收，不是单元测试

旧 `checks/` 是 117 个单元/回归脚本，追求“全覆盖”，每个几分钟。check2 的定位相反：

> **少、快、一锤定音。** 一个 case = 一个**物理场景**（原子 + 电磁场 + 时序 + 头），
> 一个**存好的参考答案**，一个 PASS/FAIL。不追覆盖率；一个 case 几十秒。

## 黑箱契约（v2）

```
物理输入（只含物理参数）  →  [引擎 + check2 标准数值策略]  →  引擎输出（固定量）
```

- **输入**：`reference/<case>.json` 的 `physical` —— 原子（种类/质量/温度）、
  电磁场（波长/绝对频率/光强/束腰/方向/偏振/轮廓）、时序、初态（头）。
  **不写任何引擎旋钮**（n_xyz、dt、M、subspace、precision…）。
- **数值旋钮**：`policy.py` 里的一份**统一标准策略**，所有 case 共用；
  它不属于参考值。这样“输入=物理”才成立。
- **输出**：引擎一定会输出的量（当前是 prepare 报告里的 `depth_mhz` /
  `omega_hz` / `sigma_um`；可直接扩到 `psi_phys`/密度，见下）。
- **参考值**：`outputs` 里的解析/求积结果 + 容差 + 出处，算一次存起来。

## 跑法

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:KMP_DUPLICATE_LIB_OK='TRUE'
D:/python310/python.exe -B -u checks/check2/run.py                 # 全部 case
D:/python310/python.exe -B -u checks/check2/run.py dipole_trap     # 只跑一个
D:/python310/python.exe -B -u checks/check2/run.py --regen         # 重算参考答案（一般不用）
```

## 目录

```
checks/check2/
  README.md
  policy.py                统一的数值策略（引擎旋钮；不属于参考）
  common.py                读参考、比较、打印
  run.py                   入口
  reference/<case>.py      参考答案的计算脚本（只跑一次）
  reference/<case>.json    存好的参考答案（v2：physical + outputs + tolerances + provenance）
  cases/<case>.py          引擎侧：物理 + 策略 → 配置；提取输出；与参考比
```

## v2 参考格式

```json
{
  "format": "check2-case-v2",
  "case": "...",
  "physical": {
    "atom":   {"species": "87Rb", "mass_kg": ..., "temperature_K": ...},
    "fields": [{"name": "...", "wavelength_nm": ..., "frequency_mhz": ...,
                "waist_um": ..., "direction": [...], "polarization": "...",
                "profile": "gaussian", "intensities_mwcm2": [...]}],
    "head":   {"kind": "thermal_harmonic", "temperature_K": ...}
  },
  "outputs": { "...": "参考值（解析/求积），按输出量的名字组织" },
  "tolerances": { "...": ... },
  "provenance": { "...": "每个参考值的公式与出处" }
}
```

## 加一个 case

1. `reference/<case>.py`：写物理输入、参考输出、容差、出处；生成 JSON（只跑一次）。
2. `cases/<case>.py`：`run(ref) -> [(名字, got, ref, rtol, note), ...]`；
   用 `policy.py` 构造引擎配置，不引入新的旋钮。
3. `run.py` 的 `CASES` 里登记；参考 JSON 提交进库，以后不再重算。

## 当前 case

- `dipole_trap`（偶极阱的“涌现势”）：
  - AC Stark ∝ I（两光强下同一 5S 态的阱深之比 = 光强之比）；
  - 绝对阱深 vs 文档收敛值（3 组基组的已知截断 ~8×10⁻⁴）；
  - 阱频 vs 焦点曲率；热宽度 vs **量子**热宽度 `σ²=(ħ/2mω)coth(ħω/2kT)`
    （经典极限在深阱径向偏低 12%——check2 第一次跑就把这个参考错误照出来了）；
  - 打印存好的反冲/散射/加热率。
  运行约 11 s。

## 待加（同一 v2 格式）

- `psi_phys`/密度输出：`keep_psi=true` 时引擎会给出 `psi_phys(dim,x,y,z)`，
  参考写成“高斯/数值函数”，在策略网格上逐点比；需固定全局相位约定
  （例如 `arg ψ(r_peak)=0`），或只比 `|ψ|²`/动量分布等规范不变量。
- `thermal_bound`：真势里的束缚态热分布（独立 3D 谱参考，声明盒子）。
