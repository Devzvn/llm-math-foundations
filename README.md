# 大模型数学基础

面向初学者的数学博客专栏。文章从问题背景和直觉讲起，再给出基础公式、数值算例、NumPy 代码与运行结果。

基础版专栏按知识依赖排列：先读向量和矩阵，再进入导数与基础概率。更高阶的数学及其算法应用留到后续专栏。

## 本地预览

需要 Node.js 22.12 或更高版本。

```bash
npm install
npm run dev
```

```bash
npm run build
npm run preview
```

## 一篇文章的开头

```yaml
---
title: 标题
section: 导引
order: 1
description: 首页卡片上的一句话。
published: true
---
```

`section` 要和 `src/site.ts` 里的分组标题一致。`order` 决定上一篇、下一篇的顺序，整个专栏共用一条序号。`published: false` 会在目录里显示为即将发布。

## 发布

推到 `main` 之后，由 GitHub Actions 发布到 `https://devzvn.github.io/llm-math-foundations/`。仓库的 Pages 来源要选 GitHub Actions。
