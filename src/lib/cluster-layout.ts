import type { CollectionEntry } from 'astro:content';
import { countWords } from './article-meta';

export interface ClusterNode {
  slug: string;
  title: string;
  summary: string;
  wordCount: number;
  tint: string;
  x: number;
  y: number;
  z: number;
  neighbors: number[];
}

type Article = CollectionEntry<'articles'>;

function tagDistances(articles: Article[]): number[][] {
  const tags = articles.map((article) => new Set(article.data.tags));
  return tags.map((a, i) => tags.map((b, j) => {
    if (i === j) return 0;
    // Untagged articles have no evidence of similarity, even to each other.
    if (!a.size || !b.size) return 1;
    let shared = 0;
    for (const tag of a) if (b.has(tag)) shared++;
    return 1 - shared / (a.size + b.size - shared);
  }));
}

function powerIteration(
  mat: number[][],
  iters: number,
  seed: number,
): { vector: number[]; value: number } {
  const multiply = (v: number[]) => mat.map((row) => dot(row, v));

  // Start from the same direction on every build.
  let vector = Array.from({ length: mat.length }, (_, i) => Math.sin(i * 17.31 + seed * 5.13));
  for (let iter = 0; iter < iters; iter++) {
    const next = multiply(vector);
    const length = Math.sqrt(dot(next, next)) || 1;
    vector = next.map((x) => x / length);
  }

  return { vector, value: dot(vector, multiply(vector)) };
}

function dot(a: number[], b: number[]): number {
  return a.reduce((sum, x, i) => sum + x * b[i], 0);
}

function classicalMDS3D(D: number[][]): number[][] {
  const n = D.length;
  // Squared distances
  const D2 = D.map((row) => row.map((d) => d * d));
  const rowSum = D2.map((r) => r.reduce((a, b) => a + b, 0));
  const grandSum = rowSum.reduce((a, b) => a + b, 0);

  // Double-centre the squared distances to obtain the Gram matrix.
  const mat = D2.map((row, i) => row.map((d, j) =>
    -0.5 * (d - rowSum[i] / n - rowSum[j] / n + grandSum / (n * n))
  ));

  const coords: number[][] = Array.from({ length: n }, () => [0, 0, 0]);
  for (let dim = 0; dim < 3; dim++) {
    const { vector, value } = powerIteration(mat, 400, dim + 1);
    const scale = Math.sqrt(Math.max(value, 0));
    for (let i = 0; i < n; i++) coords[i][dim] = vector[i] * scale;
    // Remove this axis before finding the next one.
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        mat[i][j] -= value * vector[i] * vector[j];
      }
    }
  }
  return coords;
}

function nearestNeighbors(D: number[][], k: number): number[][] {
  return D.map((row, i) =>
    row
      .map((d, j) => ({ d, j }))
      .filter((p) => p.j !== i && p.d < 1)
      .sort((a, b) => a.d - b.d)
      .slice(0, k)
      .map((p) => p.j),
  );
}

// The list markers and point cloud share a colour along the first MDS axis.
const palette = [[59, 95, 149], [74, 138, 140], [125, 154, 88], [201, 158, 58]];

function articleTint(position: number): string {
  const scaled = position * (palette.length - 1);
  const i = Math.min(Math.floor(scaled), palette.length - 2);
  const channels = palette[i].map((start, channel) =>
    Math.round(start + (palette[i + 1][channel] - start) * (scaled - i))
  );
  return `rgb(${channels.join(', ')})`;
}

export function computeClusterLayout(articles: Article[]): ClusterNode[] {
  if (!articles.length) return [];

  const D = tagDistances(articles);
  // The renderer centres and scales the points to fit the viewport.
  const coords = classicalMDS3D(D);
  const neighbors = nearestNeighbors(D, 2);
  const xs = coords.map(([x]) => x);
  const minX = Math.min(...xs);
  const spanX = Math.max(...xs) - minX || 1;

  return articles.map((a, i) => ({
    slug: a.id,
    title: a.data.title,
    summary: a.data.summary,
    wordCount: countWords(a.body ?? ''),
    tint: articleTint((xs[i] - minX) / spanX),
    x: coords[i][0],
    y: coords[i][1],
    z: coords[i][2],
    neighbors: neighbors[i],
  }));
}
