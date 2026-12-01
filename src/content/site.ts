export type Locale = 'en' | 'zh-CN';

export interface LocalizedText {
  en: string;
  zhCN: string;
}

export interface SocialLink {
  id: string;
  label: string;
  href: string;
}

export type CardArtVariant = 'notes' | 'library' | 'reading' | 'market' | 'ghost-rehearsal';

export interface FeaturedProject {
  id: string;
  title: LocalizedText;
  summary: LocalizedText;
  category: LocalizedText;
  /** Optional explicit homepage section placement. */
  section?: 'projects' | 'writing';
  repo?: string;
  /** An external https link puts a published project in the Projects section by default. */
  href?: string;
  /** Label of the card's main link. */
  cta?: LocalizedText;
  tags: string[];
  placeholder: boolean;
  art: CardArtVariant;
}

export interface MusicSettings {
  src: string;
  title: LocalizedText;
  artist: string;
  defaultVolume: number;
}

export interface SiteContent {
  name: string;
  eyebrow: LocalizedText;
  tagline: LocalizedText;
  about: LocalizedText;
  aboutLong: LocalizedText;
  interests: LocalizedText[];
  navigation: Array<{ id: string; label: LocalizedText }>;
  socialLinks: SocialLink[];
  featuredProjects: FeaturedProject[];
  music: MusicSettings;
}

export const siteContent: SiteContent = {
  name: 'Kanzaler',
  eyebrow: {
    en: 'A quiet corner of the digital sky',
    zhCN: '星夜一隅 · AI 与系统',
  },
  tagline: {
    en: 'A personal space for AI, learning, and imagination.',
    zhCN: '在代码、智能与想象之间，安放一路所思所学。',
  },
  about: {
    en: 'Curious about intelligence, systems, and craft.',
    zhCN: '对智能的本质与系统的秩序怀抱好奇，也珍惜沉下心读书写字的安静时刻。',
  },
  aboutLong: {
    en: 'Here I keep open course materials from Fudan University, interactive research prototypes, structured study notes, and papers worth a second read.',
    zhCN: '这里收藏着复旦大学的开放课程资料、一些可交互的研究实验，以及夜深后陆续整理的学习路线与论文笔记。',
  },
  interests: [
    { en: 'AI & Agents', zhCN: '人工智能' },
    { en: 'Systems', zhCN: '底层系统' },
    { en: 'Imagination', zhCN: '思考与想象' },
  ],
  navigation: [
    { id: 'home', label: { en: 'Home', zhCN: '首页' } },
    { id: 'library', label: { en: 'Library', zhCN: '资料库' } },
    { id: 'projects', label: { en: 'Projects', zhCN: '项目' } },
    { id: 'writing', label: { en: 'Notes', zhCN: '笔记' } },
    { id: 'about', label: { en: 'About', zhCN: '关于' } },
  ],
  socialLinks: [
    {
      id: 'github',
      label: 'GitHub',
      href: 'https://github.com/kanzaler123',
    },
  ],
  featuredProjects: [
    {
      id: 'learning-notes',
      title: { en: 'AI × Agent Infra Study Studio', zhCN: 'AI × Agent Infra 知识图谱与讲义' },
      summary: {
        en: 'A 43-node dual-track knowledge map covering GPU architecture, LLM inference & training systems, Agent runtimes, interactive simulators, runnable labs, and 35 core papers.',
        zhCN: '6 阶段 43 节点双轨知识图谱，贯通 GPU、推理与训练系统及 Agent 运行时，内置交互模拟器、可运行实验与 35 篇顶会论文融通精讲。',
      },
      category: { en: 'Knowledge Map', zhCN: '知识脉络' },
      section: 'writing',
      repo: 'ai-infra-study',
      href: 'https://kanzaler123.github.io/ai-infra-study/',
      cta: { en: 'Explore the handbook', zhCN: '进入知识库' },
      tags: ['AI Infra', 'Agent Infra', 'DAG', '43 Nodes'],
      placeholder: false,
      art: 'notes',
    },
    {
      id: 'course-resources',
      title: { en: 'FDU Course Resources', zhCN: '复旦课程资料库' },
      summary: {
        en: 'Notes, slides, exercises, and references organized by course.',
        zhCN: '历年整理的课程笔记、课件、习题与参考书目，分门别类，随取随用。',
      },
      category: { en: 'Open Resource', zhCN: '开放资料' },
      repo: 'fdu-course-resources',
      href: '#course-resources',
      tags: ['FDU', 'Education', 'Open Resource'],
      placeholder: false,
      art: 'library',
    },
    {
      id: 'policy-sandbox',
      title: { en: 'Greenwashing Policy Sandbox', zhCN: '漂绿政策沙盘' },
      summary: {
        en: 'A multi-agent artificial market. Move transparency, fines and audits, and watch 200 synthetic firms choose between real improvement and greenwashing.',
        zhCN: '一方由 200 家合成企业构成的人工市场。拨动透明度、罚则与核查力度，看它们在真实减排与漂绿之间如何博弈演化。',
      },
      category: { en: 'Research', zhCN: '研究原型' },
      repo: 'financial-ABM',
      href: 'https://kanzaler123.github.io/financial-ABM/',
      cta: { en: 'Open the sandbox', zhCN: '进入沙盘' },
      tags: ['Agent-based model', 'ESG', 'Policy'],
      placeholder: false,
      art: 'market',
    },
    {
      id: 'ghost-rehearsal',
      title: { en: 'Ghost Rehearsal', zhCN: '幽灵彩排' },
      summary: {
        en: 'Build an event flow and run the same simulated guests through two staffing plans. Replay both plans side by side to see where lines form and how long guests wait.',
        zhCN: '搭建活动流程，让同一批模拟来宾在两种人员配置下各走一遍。并排回放，看看队伍在哪里积压、来宾要等多久。',
      },
      category: { en: 'Event Simulation', zhCN: '活动仿真' },
      repo: 'ghost-rehearsal',
      href: 'https://kanzaler123.github.io/ghost-rehearsal/',
      cta: { en: 'Try the demo', zhCN: '体验演示' },
      tags: ['Kiroween 2026', 'Discrete-event simulation', 'A/B comparison'],
      placeholder: false,
      art: 'ghost-rehearsal',
    },
    {
      id: 'paper-reading',
      title: { en: 'Paper Reading', zhCN: '论文精读' },
      summary: {
        en: 'Summaries and reflections on papers that spark new questions.',
        zhCN: '记下那些令人眼前一亮的论文、推演细节与悬而未决的问题。',
      },
      category: { en: 'Reading', zhCN: '论文拾遗' },
      tags: ['Research', 'Learning'],
      placeholder: true,
      art: 'reading',
    },
  ],
  music: {
    src: '/audio/star-moon-fields.mp3',
    title: { en: 'Star Moon Fields', zhCN: '星月原野' },
    artist: '一颗狼星',
    defaultVolume: 0.25,
  },
};
