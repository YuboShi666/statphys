"""Bilingual example index. Each key points to a single existing lesson."""
from lessons import LESSONS, REFERENCES

TOPICS = {
    "spins": "Spins & Monte Carlo|自旋与蒙特卡洛",
    "dynamics": "Langevin & SDEs|朗之万与随机方程",
    "diffusion": "Diffusion & noise|扩散与噪声",
    "events": "Jumps & currents|跳跃与概率流",
    "analysis": "Data analysis|数据分析",
}
FORMATS = {
    "tutorial": "Walkthrough|分步教程",
    "plot": "Visualization|可视化",
    "experiment": "Experiment|对照实验",
    "interactive": "Interactive|交互实验",
    "paper": "Paper comparison|论文对照",
}

# Display order mixes topics. The same inventory powers the subject navigation.
# Each short caption describes the quantity measured in the linked example.
CARDS = (
    ("glauber", "spins", "paper", "Constrained Monte Carlo|约束蒙特卡洛",
     "Compare Glauber and Langevin updates for a 306° vision cone.|用 306° 视锥对照约束 Glauber、自利规则与朗之万动力学。",
     "constrained_glauber cone_delta_energy cone_monte_carlo mirror nonreciprocal XY Shi Moessner Alert Bukov 非互易 镜像约束 图 3"),
    ("plot-waves", "dynamics", "plot", "Coupled wave packets|耦合波包",
     "Follow two pulses through a chain of 160 oscillators.|追踪两个波包在 160 个耦合振子中的传播。", "BAOAB wave propagation 波传播"),
    ("plot-brownian", "diffusion", "plot", "Brownian motion in 2D|二维布朗运动",
     "Trace four independent paths in the plane.|在平面上追踪四条独立粒子轨迹。", "random walk 随机游走"),
    ("quickstart", "events", "tutorial", "A two-state switch|两态开关",
     "Check residence times against the stationary law.|用两态系统的停留时间检验稳态分布。", "Markov 马尔可夫"),
    ("plot-ising", "spins", "plot", "Critical Ising domains|临界伊辛磁畴",
     "Grow spin clusters on a 64 × 64 lattice with Wolff updates.|在 64 × 64 晶格上用 Wolff 算法更新自旋团簇。", "Monte Carlo 蒙特卡洛"),
    ("paths", "diffusion", "interactive", "Explore random trajectories|探索随机轨迹",
     "Switch models and seeds to compare paths and coupled sites.|切换模型和种子，对照独立轨迹与耦合格点。",
     "paths.py bridge OU Brownian Langevin ring 布朗桥 布朗运动 耦合振子"),
    ("ring", "dynamics", "tutorial", "4,096 coupled oscillators|4,096 个耦合振子",
     "Measure neighboring displacements with online statistics.|用在线统计计算相邻振子的位移关联。",
     "4096 coupled_langevin SpringNetwork BAOAB high dimension 多自由度 朗之万"),
    ("plot-xy", "spins", "plot", "Nonreciprocal XY spins|非互易 XY 自旋",
     "Inspect local alignment in a 240° vision cone.|观察 240° 视锥内自旋的局域排列。", "torque 力矩"),
    ("howse", "diffusion", "paper", "Self-propelled colloids|自驱动胶体",
     "Compare an active particle’s MSD with Howse et al., Eq. (1).|对照活性粒子的均方位移与 Howse 等人的式 (1)。",
     "active_particles Brownian motion propulsion biophysics 生物物理 布朗运动"),
    ("langevin", "dynamics", "tutorial", "Underdamped Langevin dynamics|欠阻尼朗之万动力学",
     "Test equipartition in 2,048 harmonic oscillators.|用 2,048 个谐振子检验能量均分。", "BAOAB 2048"),
    ("brownian", "diffusion", "tutorial", "Measure diffusion|测量扩散系数",
     "Infer D from the mean squared displacement of 2,048 paths.|从 2,048 条轨迹的均方位移估计扩散系数。", "2048"),
    ("monte", "spins", "tutorial", "Metropolis–Hastings sampling|Metropolis–Hastings 采样",
     "Sample a Gaussian and count effectively independent draws.|从高斯分布采样，估计有效独立样本数。", "MCMC"),
    ("xy", "spins", "tutorial", "Change the vision cone|改变视锥开角",
     "Compare magnetization, vortices and entropy production at 240° and 360°.|比较 240° 与 360° 的磁化、涡旋密度和熵产生。", "非互易 nonreciprocal"),
    ("xy-study", "spins", "experiment", "Does the XY lattice relax?|XY 系统弛豫了吗？",
     "Test two step sizes with ordered and random initial spins.|用有序与随机初态检查两种步长下的弛豫。",
     "xy_study.py nonreciprocal Langevin replica_scan vision cone 预热 非互易 视锥"),
    ("wolff", "spins", "paper", "Ising spin correlations|伊辛自旋关联",
     "Check three finite lattices against the exact bond mean.|对照三种晶格尺寸下的近邻关联与精确解。", "sample_ising critical 临界"),
    ("noise", "diffusion", "tutorial", "Colored noise covariance|有色噪声协方差",
     "Check the exponential decay of correlations in an OU bath.|检验 OU 热浴关联函数的指数衰减。", "Ornstein Uhlenbeck"),
    ("plot-fluctuations", "diffusion", "plot", "Ornstein–Uhlenbeck paths|奥恩斯坦–乌伦贝克过程",
     "Compare three stationary signals at the same relaxation rate.|观察相同弛豫率下的三条平稳信号。", "OU"),
    ("memory", "dynamics", "tutorial", "A thermal bath with memory|带记忆的热浴",
     "Represent two relaxation times with auxiliary forces.|用辅助力表示两种弛豫时间。", "GLE generalized Langevin 广义朗之万"),
    ("sde", "dynamics", "tutorial", "Write an Itô equation|自定义伊藤方程",
     "Use Milstein steps for multiplicative noise on 4,096 paths.|用 Milstein 方法求解 4,096 条含乘性噪声的轨迹。", "4096 Ito geometric Brownian"),
    ("baoab", "dynamics", "paper", "BAOAB thermal sampling|BAOAB 热平衡采样",
     "Test the position variance predicted by Leimkuhler and Matthews.|检验 Leimkuhler 和 Matthews 预测的位置方差。", "underdamped Langevin 振子"),
    ("jump", "events", "tutorial", "Read a jump trajectory|读取跳跃轨迹",
     "Recover transition counts and dwell times from a three-state path.|从三态轨迹计算转移计数和停留时间。", "Markov 马尔可夫"),
    ("thermo", "events", "tutorial", "Breaking detailed balance|细致平衡破缺",
     "Drive a three-state ring and measure entropy production.|驱动三态环，计算稳态概率流与熵产生。", "thermodynamics"),
    ("rare", "events", "tutorial", "Rare current fluctuations|稀有电流涨落",
     "Estimate a tail probability with biased trajectories.|用偏置轨迹估计电流的尾概率。", "large deviations Doob 大偏差"),
    ("barato", "events", "paper", "Molecular motor precision|分子马达的精度",
     "Compare the Fano factor with the bound of Barato and Seifert.|用法诺因子检验 Barato 和 Seifert 的精度界。", "biophysics thermodynamics 生物物理"),
    ("analysis", "analysis", "tutorial", "Correlated samples|相关样本",
     "Estimate a power spectrum and effective sample size.|估计功率谱和有效样本数。", "OU Welch"),
    ("scans", "analysis", "tutorial", "Independent replica scans|独立副本扫描",
     "Estimate diffusion and its uncertainty from 12 replicas per point.|每个参数点运行 12 个副本，估算扩散系数与标准误。", "Brownian motion 并行 布朗运动"),
    ("plotting", "analysis", "tutorial", "Plot an Ising temperature scan|绘制伊辛温度扫描图",
     "Export energy per spin with uncertainty bars to PDF.|将带误差棒的每自旋能量曲线导出为 PDF。", "Matplotlib"),
)


def catalog(recipes, plots, lang):
    """Resolve localized routes, code names and bibliographic search terms."""
    by_id = {r["id"]: r for r in recipes}
    for key, topic, kind, title, caption, terms in CARDS:
        paired = key in by_id or kind == "plot"
        english = kind == "paper" and key != "glauber"
        if paired:
            page = f"generated/{lang}/{key}"
            if key in by_id:
                record = by_id[key]
                terms += " " + record["label"] + " " + record["title"]
                api = record["api"]
            else:
                label, subject, _, api = plots[key.removeprefix("plot-")]
                terms += " " + label + " " + subject
            terms += " " + " ".join("sp."+name for name in api.split())
            terms += " " + LESSONS[key][0]
            for ref in LESSONS[key][3].split():
                terms += " " + " ".join(REFERENCES[ref])
        elif kind == "paper" and (lang == "en" or english):
            page = "applications/" + key
        else:
            page = lang + "/" + ("quickstart" if key == "ring" else key)
        yield dict(id=key, page=page, topic=topic, kind=kind, title=title, caption=caption,
                   paired=paired, english=english, terms=" ".join((key, terms, TOPICS[topic],
                              FORMATS[kind], title, caption)))
