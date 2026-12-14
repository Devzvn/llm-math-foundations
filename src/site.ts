export interface SectionMeta {
  title: string;
  num: string;
  subtitle: string;
  accent: string;
  accentMuted: string;
  tagClass: string;
}

/** 专栏的站名和分组写在这里，文章放在 src/content/notes。 */
export const site = {
  name: '大模型数学基础',
  description:
    '面向初学者的数学博客专栏：从标量、向量和矩阵开始，理解导数与基础概率。',
  author: 'Devzvn',
  authorRole: '把大模型用到的数学写成可以完整阅读的专栏文章',
  authorUrl: 'https://github.com/Devzvn',
  githubUrl: 'https://github.com/Devzvn/llm-math-foundations',
  /** 形如 owner/name。填写后，首页显示 Star，笔记页出现「在 GitHub 编辑」。 */
  githubRepo: 'Devzvn/llm-math-foundations',
  githubLabel: '仓库',
  eyebrow: '博客专栏',
  lead: '从最基础的概念和计算出发，建立学习模型需要的数学基础。',
  summary: '向量、矩阵、导数和概率。\n先打牢基础，高阶内容留到后续专栏。',
  status: '持续记录 · 从数学进入大模型',
  formats: '线性代数、微积分、概率',
  routeTitle: '建议的阅读顺序',
  routeHint: '第一次按顺序阅读，之后可以把每篇作为独立文章查阅。',
  routeFootLabel: '',
  routeFootLink: '',
  directoryTitle: '专栏目录',
  directoryHint: '文章按知识依赖排列，从向量和矩阵一路读到概率。',
  year: 2026,
  styleSourceName: 'Deep Agents 实战',
  styleSourceUrl: 'https://github.com/datawhalechina/deepagents-in-action',
};

export const sections: SectionMeta[] = [
  {
    title: '导引',
    num: 'I',
    subtitle: '先建立线性代数、微积分与概率的基础地图',
    accent: '#1a1a2e',
    accentMuted: 'rgba(26,26,46,0.06)',
    tagClass: 'bg-ink text-white',
  },
  {
    title: '线性代数',
    num: 'II',
    subtitle: '向量、矩阵，以及它们怎样变成变换',
    accent: '#b8860b',
    accentMuted: 'rgba(184,134,11,0.06)',
    tagClass: 'bg-gold text-white',
  },
  {
    title: '微积分',
    num: 'III',
    subtitle: '导数、偏导数、梯度和链式法则',
    accent: '#2b6cb0',
    accentMuted: 'rgba(43,108,176,0.06)',
    tagClass: 'bg-accent text-white',
  },
  {
    title: '概率',
    num: 'IV',
    subtitle: '事件、期望、方差和常见分布',
    accent: '#2f6f4e',
    accentMuted: 'rgba(47,111,78,0.06)',
    tagClass: 'bg-ink text-white',
  },
];

export function sectionMeta(title: string): SectionMeta {
  return (
    sections.find((section) => section.title === title) ?? {
      title,
      num: '·',
      subtitle: '',
      accent: '#1a1a2e',
      accentMuted: 'rgba(26,26,46,0.06)',
      tagClass: 'bg-ink text-white',
    }
  );
}
