import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const localizedText = z.object({
  en: z.string(),
  zhCN: z.string(),
});

const notes = defineCollection({
  loader: glob({ base: './src/content/notes', pattern: '**/*.{md,mdx}' }),
  schema: z.object({
    title: localizedText,
    summary: localizedText,
    publishedAt: z.coerce.date(),
    cover: z.string().optional(),
    draft: z.boolean().default(false),
  }),
});

const tracks = defineCollection({
  loader: glob({ base: './src/content/tracks', pattern: '**/*.md' }),
  schema: z.object({
    id: z.string().optional(),
    title: z.string().optional(),
    titleEn: z.string().optional(),
    noteTitle: z.string().optional(),
    stage: z.string().optional(),
    stageEn: z.string().optional(),
    stageOrder: z.number().int().optional(),
    order: z.number().int().optional(),
    prereqs: z.array(z.string()).optional(),
    crossPrereqs: z.array(z.string()).optional(),
    status: z.enum(['todo', 'learning', 'mastered']).optional(),
    deliverable: z.string().optional(),
  }),
});

export const collections = { notes, tracks };
