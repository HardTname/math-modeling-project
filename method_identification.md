# 方法识别清单

## Q1
- 代码文件：`src/campus_social/q1_community.py`，依赖 `graph_build.py`、`schema.py`、`io_excel.py`。
- 输入数据：`data/校园圈抽样数据.xlsx` 中的好友关系表、用户属性表、行为数据表。
- 数据预处理：清理空行和列名；学生 ID 统一为大写；删除空端点边、自环和无向重复边；用户与行为表按学生 ID 去重；行为数值列无法转数值时填 0；缺失社团填空字符串；校验行为表覆盖所有用户且好友边端点均在用户表中。
- 实际使用的方法：将学生建模为无向图节点，将好友关系建模为无向边；优先使用 NetworkX 的 Louvain 社群发现，若不可用则回退到 greedy modularity；计算社群内部结构指标、社群间原始跨边数和归一化连接强度；对 Top5 高密度社群计算属性画像与重叠度。
- 实际使用的指标：节点数、边数、平均度、全图密度、连通分量、模块度、社群规模、内部边数、内部密度、平均内部度、外部边数、conductance、density_size_score、平均全图度、平均聚类系数、社群间归一化连接强度、属性分布相似度。
- 关键公式：内部密度 \(2m_c/[n_c(n_c-1)]\)；平均内部度 \(2m_c/n_c\)；conductance \(b_c/(2m_c+b_c)\)；规模修正得分 \(\rho_c\ln(1+n_c)\)；社群间强度 \(e_{ij}/(n_i n_j)\)；社团带权 Jaccard；专业、年级分布余弦相似度；参与度相似度与经验加权重叠得分。
- 输出文件或图表：`q1_communities.csv`、`q1_top5_dense_communities.csv`、`q1_intercommunity_raw_edges.csv`、`q1_intercommunity_normalized_strength.csv`、`q1_intercommunity_matrix.csv`、`q1_community_sizes.png`、`q1_intercommunity_heatmap.png`、`q1_network_communities.png`、`q1_summary.md`。
- 结果含义：200 个用户、1198 条好友边构成一个连通无向图；Louvain 得到 9 个社群，模块度为 0.2630；内部密度最高的 5 个社群为 C7、C8、C6、C3、C0；归一化跨社群联系最强的是 C0-C3。
- 是否需要引用文献：需要。
- 建议引用文献：Louvain 社群发现引用 Blondel 等；模块度引用 Newman 与 Girvan。
- 当前实现可能存在的问题：Top5 以内部密度优先，尽管加入规模修正辅助排序，小社群仍可能天然密度偏高；社群重叠不是节点多重归属，而是属性画像相似；功能定位使用经验规则；源码中的中文字符串在 PowerShell 直接读取时显示乱码，但运行时数据与输出正常。
- 论文中应如何保守表述：称为“基于 Louvain 的单归属社群划分”和“经验画像重叠分析”，不要写成重叠社群发现或严格最优社群划分。

## Q2
- 代码文件：`src/campus_social/q2_recommend.py`，主要特征来自 `feature_engineering.py`，可选 C++ 打分来自 `cpp/src/recommend.cpp`。
- 输入数据：同 Q1 的社交图与用户属性/行为数据；目标用户来自配置 `recommend.target_user=S11`。
- 数据预处理：沿用全局预处理；候选用户限定为非 S11 且不是 S11 现有好友；程序显式检查候选集中不得包含 S11 本人或已有好友。
- 实际使用的方法：为 S11 的每个非好友候选人构造图结构特征、属性同质性特征、社团相似度、行为余弦相似度和弱关系拓展奖励；按配置中的经验权重作线性加权评分；对原始分数做 min-max 归一化到 0--100，仅用于候选内部排序。
- 实际使用的指标：共同邻居数及最大值归一化、图邻域 Jaccard、Adamic-Adar、Resource Allocation、最短路径倒数、同年级/同专业类别/同具体专业/同班二元指标、社团 Jaccard、行为余弦相似度、候选活跃度、候选度数、bridge_bonus。
- 关键公式：共同邻居 \(|\Gamma(u)\cap\Gamma(v)|\)；Jaccard \(|A\cap B|/|A\cup B|\)；Adamic-Adar \(\sum_{z\in\Gamma(u)\cap\Gamma(v)}1/\log d_z\)；Resource Allocation \(\sum 1/d_z\)；余弦相似度；线性评分 \(s=\sum_k w_k x_k\)；min-max 相对分数。
- 输出文件或图表：`q2_s11_candidates_scored.csv`、`q2_s11_top3.csv`、`q2_s11_top3_with_contrib.csv`、`q2_s11_candidate_scores.png`、`q2_summary.md`。
- 结果含义：S11 有 37 个现有好友，候选非好友 162 人；推荐 Top3 为 S19、S2、S146，0--100 相对分数分别为 100.00、96.24、94.52。
- 是否需要引用文献：需要。
- 建议引用文献：链接预测综述引用 Liben-Nowell 与 Kleinberg；Adamic-Adar 指标引用 Adamic 与 Adar；Resource Allocation 可引用 Zhou、Lu 与 Zhang。
- 当前实现可能存在的问题：权重为配置中的经验权重，不是训练得到；没有留出验证集、AUC、Precision@K 等离线评估；bridge_bonus 是人工规则；0--100 分数不是成友概率。
- 论文中应如何保守表述：称为“经验加权的好友推荐排序模型”，不要写成机器学习模型或概率预测模型。

## Q3
- 代码文件：`src/campus_social/q3_diffusion.py`，依赖 `feature_engineering.py`、`graph_build.py` 和可选 `cpp/src/diffusion.cpp`。
- 输入数据：社交图、用户行为数据；配置中话题为 `tech`，仿真时长 48 小时，起始钟点为 12 点，Monte Carlo 次数为 400。
- 数据预处理：图转 CSR 邻接数组；科技话题使用 `tech_participation`；互动频率使用 `interaction`；活跃时段映射为上午 10 点、下午 15 点、晚上 20 点、全天即时。
- 实际使用的方法：先用度中心性、介数中心性、k-core、科技话题参与度、互动频率、活跃度的经验加权分数筛选关键用户；再以最高分用户为初始发布者，按题面 logistic 转发概率进行事件驱动 Monte Carlo 扩散模拟。
- 实际使用的指标：度中心性、介数中心性、core_number、topic_participation、interaction、activity_score、key_score、平均唯一触达人数、平均唯一转发用户数、平均转发事件数、平均看到事件数、5%/50%/95% 分位数。
- 关键公式：转发概率 \(p_u(t)=1/[1+\exp(-z_u(t))]\)，其中 \(z_u(t)=-3.5+3A_u/10+2F_u/25-0.08\Delta t\)；关键用户分数为各归一化指标的经验加权和。
- 输出文件或图表：`q3_key_users_ranked.csv`、`q3_candidate_diffusion.csv`、`q3_spread_timeline.csv`、`q3_spread_stats.json`、`q3_spread_timeline.png`、`q3_summary.md`。
- 结果含义：关键用户为 S6，关键分数 0.8806，度数 59；48 小时平均唯一触达 169.93 人，平均唯一转发用户 35.81 人，平均转发事件 37.24 次；候选扩散验证显示 S6 在 Top20 中平均触达最高。
- 是否需要引用文献：需要。
- 建议引用文献：介数中心性引用 Freeman；k-core 引用 Seidman。Monte Carlo 扩散概率来自题面公式，可不额外引用。
- 当前实现可能存在的问题：关键用户分数权重为经验设定；未对权重做敏感性分析；C++ 扩散后端缺少事件字段，因此最终 Q3 使用 Python fallback；模型允许同一用户多次看到并产生多次转发事件，但唯一转发用户数单独统计。
- 论文中应如何保守表述：称为“经验加权关键用户排序”和“Monte Carlo 仿真估计”，不要写成最优影响力最大化。

## Q4
- 代码文件：`src/campus_social/q4_push_opt.py`，扩散模拟复用 `q3_diffusion.py`，可选边际评估调用 `cpp/src/push_opt.cpp`。
- 输入数据：社交图、用户行为数据；配置中话题为 `culture`，48 小时窗口，每天最多 10 次推送，候选时刻为 D1/D2 的 12:00、15:00、20:00，活跃用户阈值为活跃度中位数，最终 Monte Carlo 次数为 600。
- 数据预处理：文化话题使用 `culture_participation`；候选用户需达到活跃度分位数阈值；按文化参与度、互动频率、度数、core_number、活跃度构造优先级，只保留前 200 个候选；同一用户 48 小时内最多主动推送一次；过滤 48 小时及之后、D3 或超出天数的时刻。
- 实际使用的方法：在“候选用户 × 合法推送时刻”中逐步选择边际期望触达增益最大的动作；每天 quota 约束和最小边际收益阈值共同控制选择；方案完成后用 Python Monte Carlo 进行最终效果评估，并做多随机种子稳定性检验。
- 实际使用的指标：activity_score、候选优先级、边际触达增益、选择前后期望触达人数、平均唯一触达人数、唯一转发用户数、转发事件数、看到事件数、5%/95% 分位数、稳定性标准差。
- 关键公式：候选优先级为归一化文化参与度、互动频率、度数、core_number、活跃度的经验加权和；边际增益 \(\Delta(a\mid S)=\hat R(S\cup\{a\})-\hat R(S)\)；贪心选择 \(\arg\max_a \Delta(a\mid S)\)，若最大增益不超过 5 则停止。
- 输出文件或图表：`q4_push_plan.csv`、`q4_push_simulation_timeline.csv`、`q4_spread_stats.json`、`q4_push_simulation_timeline.png`、`q4_summary.md`。
- 结果含义：实际选择 4 次推送，均在第 1 天，用户为 S19、S13、S131、S162；最终 48 小时平均唯一触达 175.41 人，平均唯一转发用户 43.05 人，平均转发事件 48.07 次；稳定性检验 5 个 seed × 200 次的平均触达为 176.19，标准差 21.28。
- 是否需要引用文献：需要。
- 建议引用文献：贪心边际收益思想可引用 Nemhauser、Wolsey 与 Fisher 关于子模函数贪心近似的经典结果，但论文中需说明本文未证明当前仿真目标满足严格子模性，因此仅作为启发式背景。
- 当前实现可能存在的问题：贪心边际评估在 native 可用时使用 C++，最终仿真因 native 缺少事件字段而使用 Python fallback，两者对重复转发事件的处理不完全一致；只按期望触达增益优化，未显式加入社群公平覆盖或重复覆盖惩罚；结果停止于 4 次推送是由最小边际收益阈值导致，不是 quota 用满。
- 论文中应如何保守表述：称为“基于仿真的贪心推送启发式策略”，不要称为全局最优最大覆盖方案。
