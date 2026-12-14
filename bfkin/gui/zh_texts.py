"""Simplified Chinese texts of the user interface (exact texts in ZH, phrases inside composed texts in PHRASES)."""
from .texts import STAGE_TEXT, MODES, ABOUT, STUDY_NOTE, NOTE_2D, NOTE_AI

ZH = {
    # main window, menus
    "BF Kinetic Model — Muchi (1967), Yagi & Muchi (1970a, 1970b)":
        "高炉动力学模型 — Muchi (1967)，Yagi & Muchi (1970a, 1970b)",
    "&View": "视图(&V)", "&Language": "语言(&L)", "&Help": "帮助(&H)", "About": "关于",
    "Text size": "字体大小", "Small": "小", "Normal": "标准", "Large": "大", "Extra large": "特大",
    "Language": "语言", "The language will change when the program is restarted.": "重新启动程序后语言将更改。",
    "One model, three stages: 1967 → 1970a → 1970b": "一个模型，三个阶段：1967 → 1970a → 1970b",
    "1  Model": "1  模型", "2  Reproduction of the papers": "2  论文结果复现", "3  Operating study (1970b)":
        "3  操作条件研究 (1970b)", "4  Log": "4  日志", "4  2D model": "4  二维模型",
    "2D model (furnace A, stage 1970b)": "二维模型（高炉 A，1970b 阶段）",
    NOTE_2D: "炉料层：Kuwabara & Muchi (1977)，按表观安息角形成的 V 形料层，在细网格上逐层分辨。空隙率：Yagi (1982) 式 21–22。煤气流动：穿过各料层的向量 Ergun 方程 (Yagi 1982)，与各环耦合。反应与平衡：每个环内使用三篇论文的一维模型。已存储的计算（Tb = 1266、1366、1466 K，6 个环）立即显示；其他输入需要计算（约 3 分钟）。",
    NOTE_AI: "AI 代理模型：用二维模型的计算结果训练的高斯过程回归（输入：矿石安息角、风温、风量、富氧率；拉丁超立方设计）。它能立即给出结果，但只在训练范围内复现二维模型；表中给出其在未参与训练的计算上的误差。",
    "5  AI surrogate": "5  AI 代理模型", "6  Log": "6  日志", "View": "视图",
    "Ring fields (temperatures, reduction)": "环场（温度、还原度）", "Layer-resolved gas flow (fine grid)": "分层煤气流（细网格）",
    "AI surrogate of the 2D model (furnace A, stage 1970b)": "二维模型的 AI 代理（高炉 A，1970b 阶段）",
    "AI prediction": "AI 预测", "Mean error on test runs": "测试计算的平均误差",
    "Burden distribution": "炉料分布",
    "Radial rings": "径向环数", "Colour by": "着色变量", "Gas temperature": "煤气温度", "Solid temperature": "固体温度",
    "Reduction degree": "还原度", "Local gas utilisation": "局部煤气利用率", "Show / run 2D model": "显示 / 运行二维模型",
    "Layered, coke-rich centre (coke 25°, ore 28°)": "分层装料，中心焦炭多（焦 25°，矿 28°）",
    "Stronger central coke (coke 25°, ore 32°)": "加强中心加焦（焦 25°，矿 32°）",
    "Uniform (same ore/coke in every ring)": "均匀（各环矿焦比相同）", "Peripheral coke (coke 28°, ore 25°)": "边缘焦炭多（焦 28°，矿 25°）",
    # model tab
    "Model": "模型", "Stage (paper)": "阶段（论文）", "Furnace": "高炉", "Mode": "模式",
    "Blast furnace (A)": "高炉 (A)", "Blast furnace (D)": "高炉 (D)",
    "Muchi (1967): basic model": "Muchi (1967)：基础模型",
    "Yagi & Muchi (1970a): improved model": "Yagi & Muchi (1970a)：改进模型",
    "Yagi & Muchi (1970b): productivity model": "Yagi & Muchi (1970b)：生产率模型",
    "Plant production rate (as charged)": "实际产量（按装料）",
    "Productivity (W_p and C_r computed)": "生产率（计算 W_p 与 C_r）",
    "Operating conditions": "操作条件", "Blast volume Fb": "风量 Fb", "Blast temperature Tb": "风温 Tb",
    "Blast humidity (steam)": "鼓风湿度（蒸汽）", "Top pressure P0 (abs)": "炉顶压力 P0（绝对）",
    "O₂ enrichment xO2": "富氧率 xO2", "Ore diameter dp1 (1970b)": "矿石粒径 dp1 (1970b)",
    "Pre-reduction fs0 (1970b)": "预还原率 fs0 (1970b)", "Heat transfer hp (1970a/b)": "传热系数 hp (1970a/b)",
    "Ranz, single particle (Eq. 12)": "Ranz，单颗粒 (式 12)", "Ranz, packed bed (Eq. 13)": "Ranz，填充床 (式 13)",
    "Load the paper's conditions for this furnace / stage": "载入该高炉/阶段的论文条件",
    "Run model": "运行模型", "Export profiles (CSV)": "导出分布 (CSV)", "Profiles": "沿高度分布",
    "Reaction rates": "反应速率", "Results table": "结果表", "Quantity": "项目", "Run failed": "计算失败",
    "Computing… (plant mode: about 20 s; productivity mode: 1-3 minutes)":
        "计算中…（实际产量模式约 20 秒；生产率模式 1–3 分钟）",
    # reproduction tab
    "Figures and tables of the three papers": "三篇论文的图和表",
    "Recompute this item with the model": "用模型重新计算此项", "Computation failed": "计算失败",
    "Muchi (1967) — basic model": "Muchi (1967) — 基础模型",
    "Yagi & Muchi (1970a) — improved model": "Yagi & Muchi (1970a) — 改进模型",
    "Yagi & Muchi (1970b) — productivity": "Yagi & Muchi (1970b) — 生产率",
    "Furnace D: profiles on Fig. 7, top gas (Table 4) and coke rate": "高炉 D：图 7 上的分布、炉顶煤气（表 4）和焦比",
    "Furnace A: profiles on Fig. 6, top gas (Table 6) and coke rate": "高炉 A：图 6 上的分布、炉顶煤气（表 6）和焦比",
    "Table 2: W_p, C_r and top gas, hp from Eq. (12) and Eq. (13)": "表 2：W_p、C_r 和炉顶煤气，hp 取式 (12) 和式 (13)",
    "Fig. 1: silicon in pig iron vs melt temperature": "图 1：生铁含硅量与熔体温度",
    "What each paper changes: furnaces A and D in the three stages": "每篇论文的改变：高炉 A 和 D 的三个阶段",
    "Fig. 3: top pressure": "图 3：炉顶压力", "Fig. 4: ore diameter": "图 4：矿石粒径", "Fig. 5: blast volume": "图 5：风量",
    "Fig. 6: blast temperature": "图 6：风温",
    "Fig. 7: blast temperature with steam (flame temperature kept)": "图 7：加湿鼓风时的风温（保持理论燃烧温度）",
    "Fig. 9: oxygen enrichment": "图 9：富氧", "Fig. 11: pre-reduction of the ore": "图 11：矿石预还原",
    "Section VI.1 / Fig. 13: rate constant of indirect reduction k1": "第 VI.1 节 / 图 13：间接还原速率常数 k1",
    "Section VI.2 / Fig. 14: rate constant of solution loss k2": "第 VI.2 节 / 图 14：碳溶反应速率常数 k2",
    "Fig. 15: gas-solid heat-transfer coefficient": "图 15：气固传热系数", "Fig. 17: heat loss through the wall": "图 17：炉墙热损失",
    # study tab
    "Study (furnace A, stage 1970b, productivity mode)": "研究（高炉 A，1970b 阶段，生产率模式）",
    "Variable": "变量", "From": "从", "To": "到", "Points": "点数", "Run study": "运行研究", "Study failed": "研究失败",
    "Top pressure P0 (×10⁴ kg/m²)": "炉顶压力 P0 (×10⁴ kg/m²)", "Blast volume Fb (Nm³/min)": "风量 Fb (Nm³/min)",
    "Blast temperature Tb (K)": "风温 Tb (K)", "Steam (g/Nm³)": "蒸汽 (g/Nm³)", "O₂ enrichment (%)": "富氧率 (%)",
    "Ore diameter dp1 (mm)": "矿石粒径 dp1 (mm)", "Pre-reduction fs0 (-)": "预还原率 fs0 (-)",
    "converged": "收敛", "yes": "是", "no": "否", "this model": "本模型", "model": "模型", "paper": "论文",
    # plots, widgets
    "Save figure (PNG, 300 dpi)": "保存图片 (PNG, 300 dpi)", "Save figure": "保存图片",
    "No results yet — press the compute / run button on the left.": "尚无结果 — 请按左侧的计算/运行按钮。",
}

ZH[STAGE_TEXT["1967"]] = ("Muchi (1967)，Trans. ISIJ 7:223。从料线到风口水平的稳态一维逆流模型：CO 和 H₂ 间接还原（未反应核模型）、"
                          "碳溶反应、熔融浮氏体直接还原、石灰石分解、焦炭 + H₂O；水煤气变换处于平衡；反应速率按 1 atm；"
                          "固体比热为温度的线性函数。产量取实际值。")
ZH[STAGE_TEXT["1970a"]] = ("Yagi & Muchi (1970a)，Trans. ISIJ 10:181，“改进模型”：+ 渣中 SiO₂ 还原（生铁含硅）、水煤气变换按速率计算"
                           "（高炉 A）、按组分计算的固体比热、可选传热关联式（Ranz，单颗粒式 12 / 填充床式 13）。高炉 A 采用表 2 的"
                           "炉顶压力 (2.033e4 kg/m²)。")
ZH[STAGE_TEXT["1970b"]] = ("Yagi & Muchi (1970b)，Trans. ISIJ 10:392：+ 煤气压力对反应速率的影响、矿石反应采用矿石粒径、"
                           "k1 = exp(6.3586 - 6877.8/RT)（式 32）、k2 = 2.99e13 exp(-80000/RT)（式 4）。生产率模式：计算产量 W_p 和碳比 C_r，"
                           "使矿石在风口水平被还原且焦炭平衡闭合。")
ZH[ABOUT] = ("高炉动力学模型\n\n一个稳态一维高炉动力学模型，按以下三篇论文分三个阶段重建：\n"
             "  Muchi, I. (1967) Mathematical model of blast furnace. Trans. ISIJ 7, 223-237.\n"
             "  Yagi, J., Muchi, I. (1970a) Improved mathematical model for estimating process variables in blast "
             "furnace. Trans. ISIJ 10, 181-187.\n"
             "  Yagi, J., Muchi, I. (1970b) Theoretical estimations on the longitudinal distributions of process "
             "variables in blast furnace and on its productivity. Trans. ISIJ 10, 392-405.\n\n"
             "北京科技大学《钢铁冶金学 (I)》课程项目。见 README.md 和 DATA_SOURCES.md。")
ZH[STUDY_NOTE] = ("其他条件为 Yagi & Muchi (1970b) 的标准操作：P0 = 2.033e4 kg/m²，Fb = 2942.2 Nm³/min，Tb = 1366 K，"
                  "蒸汽 23.2 g/Nm³，dp1 = 19.35 mm。每个点为一次生产率计算（约 30–60 秒）。")

PHRASES = {
    # result texts, table rows, plot labels (composed texts)
    "Production rate W_p (t/h)": "产量 W_p (t/h)", "Carbon ratio C_r (kg C/t)": "碳比 C_r (kg C/t)",
    "Coke rate (kg/t pig)": "焦比 (kg/t 生铁)", "Top gas temperature T0 (K)": "炉顶煤气温度 T0 (K)",
    "Top gas CO x0 (-)": "炉顶煤气 CO x0 (-)", "Top gas CO2 y0 (-)": "炉顶煤气 CO2 y0 (-)",
    "Top gas H2 w0 (-)": "炉顶煤气 H2 w0 (-)", "Top gas H2O v0 (-)": "炉顶煤气 H2O v0 (-)",
    "CO utilisation η_CO (-)": "CO 利用率 η_CO (-)", "H2 utilisation η_H2 (-)": "H2 利用率 η_H2 (-)",
    "Reduction at the tuyere level fs (-)": "风口水平还原率 fs (-)",
    "Gas pressure at the tuyere level (×10⁴ kg/m²)": "风口水平煤气压力 (×10⁴ kg/m²)",
    "Flame temperature (K)": "理论燃烧温度 (K)", "Wall coefficient U (kcal/m²·h·K)": "炉墙传热系数 U (kcal/m²·h·K)",
    "Si in pig iron (wt%)": "生铁含硅 (wt%)", "NOT converged — check the inputs": "未收敛 — 请检查输入",
    "converged": "已收敛", "coke rate": "焦比", "Temperature (K)": "温度 (K)",
    "Distance from the stock line z (m)": "距料线距离 z (m)", "Fraction (-)": "分数 (-)",
    "fs (ore reduction)": "fs（矿石还原率）", "fl (limestone decomposition)": "fl（石灰石分解率）",
    "Mole fraction (-)": "摩尔分数 (-)", "Gas pressure (×10⁴ kg/m²)": "煤气压力 (×10⁴ kg/m²)",
    "gas T": "煤气 T", "solid t": "固体 t", "Rate (kgmol/m³·h)": "速率 (kgmol/m³·h)",
    "Reduction of the ore": "矿石还原", "Coke, limestone and silica": "焦炭、石灰石和二氧化硅",
    "paper, Fig.": "论文，图", "paper (Table 2)": "论文（表 2）", "paper at the tuyeres": "论文（风口）",
    "this model, Fb = 3500": "本模型，Fb = 3500", "Furnace D, stage": "高炉 D，阶段", "Furnace A, stage": "高炉 A，阶段",
    "W_p (model)": "W_p（模型）", "C_r (model)": "C_r（模型）",
    "Top pressure P0 (×10⁴ kg/m²)": "炉顶压力 P0 (×10⁴ kg/m²)", "Ore diameter dp1 (mm)": "矿石粒径 dp1 (mm)",
    "Oxygen enrichment xO2 (%)": "富氧率 xO2 (%)", "Activation energy of k1 (kcal/mol)": "k1 活化能 (kcal/mol)",
    "Frequency factor A of k2 (m³/kg·h)": "k2 频率因子 A (m³/kg·h)", "Melt temperature at the tuyere level t1 (K)":
        "风口水平熔体温度 t1 (K)", "Si at the tuyere level (wt%)": "风口水平含硅 (wt%)",
    "Top gas temperature T0 (K)": "炉顶煤气温度 T0 (K)", "η_CO at the top (-)": "炉顶 η_CO (-)",
    "plant production rate": "实际产量", "Increase in production ξ_p, coke saving ζ_c (%)": "增产率 ξ_p、节焦率 ζ_c (%)",
    "Grey: Muchi (1967) Fig.": "灰色：Muchi (1967) 图", "colour: this model, same data": "彩色：本模型，相同数据",
    "Model (colour)": "模型（彩色）",
    "Direction of the change": "变化方向", "same as the paper": "与论文相同", "OPPOSITE to the paper": "与论文相反",
    "Paper (text)": "论文（正文）", "Conditions": "条件", "Quantity": "项目", "Observed": "实测",
    "Muchi calc.": "Muchi 计算", "Model": "模型", "Case": "工况", "fs at tuyeres": "风口 fs",
    "Paper Eq.12": "论文 式12", "Model Eq.12": "模型 式12", "Paper Eq.13": "论文 式13", "Model Eq.13": "模型 式13",
    "Ore charged W_o (t/h)": "矿石装入量 W_o (t/h)", "Coke W_c (t/h)": "焦炭 W_c (t/h)",
    "Carbon ratio C_r (kg/t)": "碳比 C_r (kg/t)", "Top gas T0 (K)": "炉顶煤气 T0 (K)",
    "Computing with the model…": "正在用模型计算…", "Not available": "不可用",
}
