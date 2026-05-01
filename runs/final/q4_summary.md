# Q4 文化类话题推送优化

- 初始来源: system_push；不额外假设文化关键用户自动发帖扩散
- 实际推送人数: 3
- 每天 quota: 第 1 天最多 10 次；第 2 天最多 10 次；第 1 天实际 3 次；第 2 天实际 0 次
- 贪心停止阈值: marginal_gain <= 5.00 时停止
- 推送时间窗口: [0, 48) 小时，候选时刻仅来自配置 `push_time_candidates`
- 48 小时预计触达人数 reached_users: 171.45
- 48 小时预计转发用户数 reposted_users: 41.48
- 触达人数 5%-95% 区间: 142 - 191
- 贪心边际评估使用 C++ native simulation: 是
- 最终 Monte Carlo 使用 C++ native simulation: 是
- 贪心后局部替换校验: 启用；迭代次数 20000；采纳替换 1 次；最佳提升 0.59
- 候选方案统一复评: 启用；候选方案 6 个；5 个 seed × 10000 次；最终选择 local_search
- 稳定性验证: 5 个 seed × 2000 次模拟，final reached_users mean=171.95, std=30.62, p05=144, p95=191；使用 C++ native simulation: 是
- 边际收益检查: 最小边际收益 10.84，3/3 个选择高于阈值

## 推送计划

| push_order | slot_label | relative_hour | student_id | active_period | culture_participation | interaction | degree | marginal_gain | expected_spread_after_select |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | D1 12:00 | 0.0 | S19 | 晚上 | 10.0 | 18.9 | 25 | 126.3337 | 126.3337 |
| 2 | D1 12:00 | 0.0 | S131 | 下午 | 8.0 | 25.0 | 14 | 12.274699999999996 | 172.13555 |
| 3 | D1 12:00 | 0.0 | S13 | 下午 | 10.0 | 15.4 | 28 | 10.843999999999994 | 171.3646 |

策略约束：候选动作仍为“活跃用户 × 合法推送时刻”；推送时刻必须来自配置 `push_time_candidates` 且严格小于 48 小时；第 1 天 [0,24) 和第 2 天 [24,48) 各最多 10 次推送；同一用户 48 小时内最多主动推送一次。被推送用户在推送时刻立刻看到；好友只能在自己的下一次活跃时段看到；文化类话题使用 `culture_participation` 作为主题参与度。
