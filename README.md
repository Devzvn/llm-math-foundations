# 大模型数学基础

学大模型之前要先补上的数学。模型里反复出现的是四块：线性代数、微积分、概率、优化。这些笔记只记真正会用到的那一部分，不从公理讲到定理全集。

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

## 一篇笔记的开头

```yaml
---
title: 标题
section: 导引
order: 1
description: 首页卡片上的一句话。
published: true
---
```

`section` 要和 `src/site.ts` 里的分组标题一致。`order` 决定上一篇、下一篇的顺序，整本笔记共用一条序号。`published: false` 会在目录里显示为即将发布。

## 发布

推到 `main` 之后，由 GitHub Actions 发布到 `https://devzvn.github.io/llm-math-foundations/`。仓库的 Pages 来源要选 GitHub Actions。
