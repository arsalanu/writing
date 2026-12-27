import { countWords } from './article-meta';

export interface ClusterNode {
  slug: string;
  title: string;
  summary: string;
  tags: string[];
  date: string;
  wordCount: number;
  x: number;
  y: number;
  z: number;
  neighbors: number[];
}

export interface RawArticle {
  slug: string;
  body: string;
  data: {
    title: string;
    summary: string;
    tags: string[];
    date: Date;
  };
}

function tagDistances(articles: RawArticle[]): number[][] {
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
  const n = mat.length;
  // Deterministic init
  let v = new Array(n).fill(0).map((_, i) => Math.sin(i * 17.31 + seed * 5.13));
  let norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
  v = v.map((x) => x / norm);

  for (let iter = 0; iter < iters; iter++) {
    const w = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      let s = 0;
      const row = mat[i];
      for (let j = 0; j < n; j++) s += row[j] * v[j];
      w[i] = s;
    }
    let nrm = 0;
    for (const x of w) nrm += x * x;
    nrm = Math.sqrt(nrm) || 1;
    for (let i = 0; i < n; i++) v[i] = w[i] / nrm;
  }

  // Rayleigh quotient for eigenvalue
  let value = 0;
  for (let i = 0; i < n; i++) {
    let s = 0;
    const row = mat[i];
    for (let j = 0; j < n; j++) s += row[j] * v[j];
    value += v[i] * s;
  }
  return { vector: v, value };
}

function classicalMDS3D(D: number[][]): number[][] {
  const n = D.length;
  // Squared distances
  const D2 = D.map((row) => row.map((d) => d * d));
  const rowSum = D2.map((r) => r.reduce((a, b) => a + b, 0));
  const grandSum = rowSum.reduce((a, b) => a + b, 0);
  // Double centre
  const B: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      B[i][j] = -0.5 * (D2[i][j] - rowSum[i] / n - rowSum[j] / n + grandSum / (n * n));
    }
  }

  const coords: number[][] = Array.from({ length: n }, () => [0, 0, 0]);
  const mat = B.map((row) => [...row]);
  for (let dim = 0; dim < 3; dim++) {
    const { vector, value } = powerIteration(mat, 400, dim + 1);
    const scale = Math.sqrt(Math.max(value, 0));
    for (let i = 0; i < n; i++) coords[i][dim] = vector[i] * scale;
    // Deflate B' = B - value * v v^T
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        mat[i][j] -= value * vector[i] * vector[j];
      }
    }
  }
  return coords;
}

function normaliseCoords(coords: number[][], radius = 1.25): number[][] {
  let maxAbs = 0;
  for (const c of coords) for (const v of c) if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  const scale = maxAbs > 1e-9 ? radius / maxAbs : 1;
  return coords.map((c) => c.map((v) => v * scale));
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

export function computeClusterLayout(articles: RawArticle[]): ClusterNode[] {
  if (!articles.length) return [];

  const D = tagDistances(articles);
  const rawCoords = classicalMDS3D(D);

  // Sanitise NaNs (defensive)
  for (const c of rawCoords) {
    for (let k = 0; k < 3; k++) if (!Number.isFinite(c[k])) c[k] = 0;
  }

  const coords = normaliseCoords(rawCoords, 1.25);
  const neighbors = nearestNeighbors(D, 2);

  return articles.map((a, i) => ({
    slug: a.slug,
    title: a.data.title,
    summary: a.data.summary,
    tags: a.data.tags,
    date: a.data.date.toISOString(),
    wordCount: countWords(a.body),
    x: coords[i][0],
    y: coords[i][1],
    z: coords[i][2],
    neighbors: neighbors[i],
  }));
}
