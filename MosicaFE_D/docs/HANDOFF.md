# 开发交接（0.2.1，2026-09-30）

## 当前约定

- 工作区 D:/pycharm/MyProjects/firstprojects；库 MosicaFE_D，主程序 dcm_pro。
- 使用 D:/anaconda/envs/AI4Sci/python.exe。
- 用户最新要求覆盖早期目标：只要求 Darcy 速度 L2 二阶、P0 压力 L2 一阶；浓度逻辑正确、DCM 稳定运行，不要求浓度阶数。
- 默认增强元素沿用已授权的六维完整仿射投影，内部旋转向量矩；旧五维元素可显式选择，两者 DOF 不可混用。不调整稳定化匹配 CSV。

## 已完成

网格、增强 mVEM、标量 VEM、CM/DCM 三阶段、CPU/CUDA、耦合更新、初值/边界/源项、误差与图形、输出留档、随机模型及原子检查点恢复均已实现。

本轮补齐当前验收：去除浓度阶数门槛；独立浓度误差接口及解析积分测试；保存场的时间、形状、快照和误差复核；恢复参考复核；Darcy 网格尺寸检查；一键验收及已有 DCM 结果复核入口。修复正式验证脚本引用旧且缺少元素标识的 Darcy CSV 的问题。

145 项测试通过；五类网格 n=8/16/32 的 Darcy 表已重新生成。16 个 DCM 用例（含两个 100 步长时程）通过增强复核，本轮另重跑 Example32 和随机通道恢复链。详细数值与限制见 VALIDATION.md，机器验收见 dcm_pro/outputs/validation_summary.json。

## 运行

```powershell
& D:/anaconda/envs/AI4Sci/python.exe dcm_pro/run_simulation.py --mode dcm --optimizer lbfgs --lr 0.5 --epochs 100 --training-points 256 --final-time 0.05
& D:/anaconda/envs/AI4Sci/python.exe dcm_pro/run_validation.py --suite extended --verify-existing-dcm
& D:/anaconda/envs/AI4Sci/python.exe dcm_pro/save_progress.py --directory dcm_pro/outputs/progress
```

--verify-existing-dcm 只省去 DCM 重训，仍执行测试和 Darcy 收敛。重新训练完整套件时去掉此参数。训练目标未达不影响本次稳定性验收，但必须保留真实训练记录；显式 --strict-training 仍会终止未达标训练。

当前进度快照在工作区 dcm_pro/outputs/progress；工作区外旧 dcm_progress 为历史记录，不应覆盖本文件的最新约定。

## 范围与保留

本次用户要求不依赖浓度阶数、128×128/T=2 研究或 PINN 充分训练统计；MS-PINN、AMR、多重网格和混合浓度边界标签属于后续扩展，不影响当前范围验收。

原始参考代码和历史结果保留，其他研究目录没有修改，未创建 Git 提交。恢复要求网格、物理、离散和训练配置一致；新检查点含 SHA-256 与独立代次入口，最新指针原子替换。
