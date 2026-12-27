const TECHNICAL_TAGS = new Set([
  'ml-systems',
  'llms',
  'infra',
  'gpu',
  'numerics',
  'performance',
  'training',
  'storage',
  'retrieval',
  'evaluation',
  'debugging',
  'python',
  'tools',
]);

export const getArticleCategory = (tags: readonly string[]) =>
  tags.some((tag) => TECHNICAL_TAGS.has(tag)) ? 'technical' : 'misc';

export const formatArticleDate = (date: Date) =>
  new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }).format(date);

export const countWords = (body: string) => {
  const text = body
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/!\[[^\]]*]\([^)]*\)/g, ' ')
    .replace(/\[([^\]]+)]\([^)]*\)/g, '$1')
    .replace(/[#>*_`~|[\]{}()\\-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return text.match(/[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?/g)?.length ?? 0;
};

export const estimateReadingMinutes = (body: string, wordsPerMinute = 220) =>
  Math.max(1, Math.ceil(countWords(body) / wordsPerMinute));

export const formatReadingTime = (minutes: number) =>
  minutes === 1 ? '1 min read' : `${minutes} min read`;
