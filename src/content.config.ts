import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const articles = defineCollection({
  loader: glob({
    base: './blog_posts',
    pattern: '*/main.md',
    generateId: ({ entry }) => entry.replace(/\/main\.md$/, ''),
  }),
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    updated: z.coerce.date().optional(),
    tags: z.array(z.string()).default([]),
    series: z.string().optional(),
    summary: z.string(),
    embedding_text: z.string().optional(),
    draft: z.boolean().default(false),
  }),
});

export const collections = { articles };
