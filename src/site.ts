export interface SectionMeta {
  title: string;
  num: string;
  subtitle: string;
  accent: string;
  accentMuted: string;
  tagClass: string;
}

/** 新建笔记项目时，先改这里，再往 src/content/notes 加 Markdown。 */
export const site = {
  name: '大模型数学基础',
  description:
    '学大模型之前要先补上的数学：线性代数、微积分、概率和优化。只记模型里真正会用到的那一部分。',
  author: 'Devzvn',
  authorRole: '把大模型要用的数学写成可以回看的笔记',
  authorUrl: 'https://github.com/Devzvn',
  githubUrl: 'https://github.com/Devzvn/llm-math-foundations',
  /** 形如 owner/name。填写后，首页显示 Star，笔记页出现「在 GitHub 编辑」。 */
  githubRepo: 'Devzvn/llm-math-foundations',
  githubLabel: '仓库',
  eyebrow: '学习笔记',
  lead: '先把数学补上，再去看模型。',
  summary: '向量、导数、概率和梯度下降。\n这些笔记只记大模型真正会用到的那一部分。',
  status: '持续记录 · 从数学进入大模型',
  formats: '线性代数、微积分、概率、优化',
  routeTitle: '建议的阅读顺序',
  routeHint: '先看这三篇，后面的笔记顺着同一条线往下补。',
  routeFootLabel: '想自己加一篇？',
  routeFootLink: '看笔记怎么续写',
  directoryTitle: '笔记目录',
  directoryHint: '按四块数学排列。新笔记放进 src/content/notes。',
  year: 2026,
  styleSourceName: 'Deep Agents 实战',
  styleSourceUrl: 'https://github.com/datawhalechina/deepagents-in-action',
};

export const sections: SectionMeta[] = [
  {
    title: '导引',
    num: 'I',
    subtitle: '看这四块数学分别卡在模型的哪一步',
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
    subtitle: '导数、链式法则和梯度',
    accent: '#2b6cb0',
    accentMuted: 'rgba(43,108,176,0.06)',
    tagClass: 'bg-accent text-white',
  },
  {
    title: '概率',
    num: 'IV',
    subtitle: '条件概率、softmax 和似然',
    accent: '#2f6f4e',
    accentMuted: 'rgba(47,111,78,0.06)',
    tagClass: 'bg-ink text-white',
  },
  {
    title: '优化',
    num: 'V',
    subtitle: '沿负梯度把损失降下去',
    accent: '#7a3e5c',
    accentMuted: 'rgba(122,62,92,0.06)',
    tagClass: 'bg-gold text-white',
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
