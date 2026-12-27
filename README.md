# elephant in the room

## Build the site

Use Node.js 22 and run these commands from the repository root.

```sh
npm ci
npm run check
npm run build
```

The static site is written to `dist/`. To preview changes as you write, run
`npm start` and open <http://localhost:4321/writing/>.

## Add an article

Create `blog_posts/<slug>/main.md`. The folder name becomes the article URL
at `/writing/articles/<slug>/`.

```markdown
---
title: "Your title"
date: 2026-10-26
summary: "A short description of the article."
tags: [training, expert-parallelism]
---

Write the article here.
```

- `title`, `date` and `summary` are required. Use `summary: ""` to omit the subtitle.
- Reuse tags from related posts to group articles in the list and point cloud.
- Save images beside `main.md` and link them with `![Description](diagram.png)`.
- Use `$...$` for inline maths. For centred equations, put each `$$` on its own line.

Commit the article and its images, then push to `main`. GitHub Actions
publishes the site at <https://arsalanu.github.io/writing/>.
