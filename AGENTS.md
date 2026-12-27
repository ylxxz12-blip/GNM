# 人像重建与跨会话接续

三个仓库共用 `feature/portrait-workflow` 分支。处理人像任务时，先读相邻目录 `../humanoit/docs/` 下的 [三仓库工作流](https://github.com/ylxxz12-blip/humanoit/blob/feature/portrait-workflow/docs/portrait-workflow.md)（`portrait-workflow.md`）和 [统一面部精修说明](https://github.com/ylxxz12-blip/humanoit/blob/feature/portrait-workflow/docs/portrait-retouch.md)（`portrait-retouch.md`）。只有当前仓库时可通过链接查看。跨仓库文档缺失时仍按下面的本仓库规则工作。

新角色按自己的照片先做正面，检查白模并保护认可的正面，再联合校准多角度。沿用同一头模和贴图，把相机与表情分开。已有工程优先从其参数和记录继续，使用 Humanoit 共享脚本保留每次 AI 修改的部位、数值与原因。参考图、模型、贴图、专用参数与验证产物留在仓库外。

## 单照人像工作流

在 GNM、HumanReconstruct 和 humanoit 的联合工作流中，**面部三维结构与本人相似度是最高优先级**。保留 GNM 中性网格与原照姿态作为基线。先校准相机，再用白模检查原照角度、标准正面、45° 和侧面。先评估脸型与深度，再评估五官，最后处理外观。二维误差不能替代三维验收。

三仓库并排时，完整验收规则见工作区的 `humanoit/docs/portrait-gnm.md`。
