# 上游源码快照（只读）

这个目录是 [antfu/img-auto-parallax](https://github.com/antfu/img-auto-parallax) **v0.3.2**（commit `1ff5eac45aea218eb3e4ada8ac5eb7d72b1fba5f`）里 `packages/img-auto-parallax/src/` 的部分文件快照，用来给报告和移植手册提供可追溯的引用（文件内容与上游逐字节一致）。

- 许可：MIT（上游 LICENSE.md）
- **不参与构建**：这些文件保留了上游的相对导入（`./storage`、`./node`、`./fit` 等），本仓库没有对应的完整包，因此不要在这里 `import` 或打包。
- 想看可运行的实现，用 `gallery/src/`（WebGL2 移植，可跑）和 `tools/*.mjs`（离线深度生成，可跑）。
