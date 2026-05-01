# Campus Social

校园社交平台“好友关系与社交价值”分析工程。项目采用 Python + C++ 混合架构：

- Python 负责 Excel 读取、数据清洗、社交图构建、特征工程、模型编排、可视化和结果导出。
- C++ 通过 pybind11 提供候选好友批量打分、Monte Carlo 信息传播模拟、推送边际增益评估。
- 如果 native 扩展不可用，Python 会自动回退到纯 Python 实现，仍会完整输出结果。

## Quick Start

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
powershell -ExecutionPolicy Bypass -File .\scripts\build_native.ps1
python -m campus_social.cli --config configs\default.yaml --input data\校园圈抽样数据.xlsx --output runs\final
```

如果 `data\校园圈抽样数据.xlsx` 不在工程目录中，CLI 会继续尝试上一级目录的 `data` 文件夹。

## Outputs

全部结果写入 `runs/final/`，包括四问 CSV/JSON/Markdown 结果和 PNG 图像：

- `q1_communities.csv`
- `q1_top5_dense_communities.csv`
- `q1_intercommunity_matrix.csv`
- `q1_summary.md`
- `q2_s11_candidates_scored.csv`
- `q2_s11_top3.csv`
- `q2_summary.md`
- `q3_key_users_ranked.csv`
- `q3_spread_timeline.csv`
- `q3_spread_stats.json`
- `q3_summary.md`
- `q4_push_plan.csv`
- `q4_push_simulation_timeline.csv`
- `q4_spread_stats.json`
- `q4_summary.md`
- `summary.md`

## Tests

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\test.ps1
```
