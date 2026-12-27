# elephant in the room

## Local setup

### Prerequisites

You need **Node.js 20 or newer**.

```sh
node --version   # should print v20.x or higher
```

If it doesn't, install it:

```sh
brew install node          # macOS, system-wide
# or, if you want per-project Node versions like pyenv for Python:
brew install fnm && fnm install --lts
```

### There is no `venv` — and you don't need one

The Node equivalent of a Python virtualenv is `./node_modules/`, which
`npm install` creates in this directory. There is no activation step:
when you run `npm` or `npx` from this directory, it automatically uses
the local `node_modules`. The mental map:

| Python                            | Node / Astro                          |
| --------------------------------- | ------------------------------------- |
| `python3` / `python`              | `node`                                |
| `pip install -r requirements.txt` | `make install` (wraps `npm install`)  |
| `.venv/` directory                | `./node_modules/` directory           |
| `source .venv/bin/activate`       | nothing — `cd` into this dir is enough |
| `flask run` / `uvicorn app:app`   | `make dev`                            |
| `requirements.txt` (versions)     | `package.json` + `package-lock.json`  |

`package.json` lists declared dependencies; `package-lock.json` pins the
exact resolved versions (commit both).

### First time, in this directory

```sh
make install
```

This populates `./node_modules/` (~400 packages, one-off, ~2 min). After
this you do not need to think about dependencies again unless you change
`package.json` — at which point `make install` reconciles.

### Day-to-day

```sh
make dev
```

Open <http://localhost:4321/writing/>. Edits to articles, layouts, styles, or
components hot-reload in the browser automatically.

Stop with `Ctrl+C`.

### Other commands

```sh
make build      # build the static site into ./dist
make preview    # serve the production build locally (sanity check)
make check      # type-check + validate content frontmatter
make clean      # nuke node_modules, dist, .astro cache (full reset)
make help       # list available commands
```

`make` with no argument prints `help`.

---

## Project layout

- `blog_posts/<slug>/main.md` — the articles, loaded directly from this repository
- `src/content.config.ts` — article discovery and frontmatter schema
- `src/pages/` — Astro page templates (one file per route)
- `src/layouts/` — page shells (BaseLayout, ArticleLayout)
- `src/components/` — Header, Footer, etc.
- `src/styles/` — design tokens + base CSS
- `astro.config.mjs` — Astro + markdown plugin config (KaTeX, expressive-code, smartypants)
- `public/` — static files served as-is (favicon, etc.)

---

## Adding an article

Create a folder in `blog_posts/<slug>/` and put your article in `main.md`.
The blog reads these files directly; there is no copy or registration step.
The folder name becomes the URL: `/writing/articles/<slug>/`.

Start `main.md` with frontmatter matching `src/content.config.ts`:

```yaml
---
title: "Your title"
date: 2026-10-26
tags: [some, tags]
summary: "One-line summary used in the list view and as meta description."
---

Body in Markdown. Supports headings, code blocks, math ($x^2 + 1$),
GFM tables, smart quotes, and so on.
```

`title`, `date`, and `summary` are required. Optional fields include
`updated`, `series`, and `draft: true` (which hides the article).

Tags determine the folder category and point cloud layout. Reuse broad tags
like `training` and specific ones like `expert-parallelism` across related posts.
The layout uses Jaccard similarity (shared tags divided by distinct tags across
both posts). Each post selects up to two neighbours with at least one shared
tag. Untagged posts appear without links.

For a centred display equation, put each `$$` delimiter on its own line.
The Markdown parser treats `$$x^2$$` on a single line as inline maths.

Keep images beside `main.md` and use relative Markdown paths, for example
`![Diagram description](diagram.png)`. For a caption, use a `<figure>` wrapper
with a blank line before and after the Markdown image, followed by a
`<figcaption>`. Use `$...$` for inline equations, `$$` on separate lines for
display equations, and fenced code blocks with a language name for highlighting.

From the repository root

1. Run `make dev` and open <http://localhost:4321/writing/> to preview. Saved edits are
   picked up automatically, including edits in `blog_posts/`.
2. Run `make check` and `make build` before publishing.
3. Commit and push to `main`. GitHub Actions builds and publishes `dist/` to
   <https://arsalanu.github.io/writing/>.

The article automatically appears in the folder list and cluster, and gets its
own page. No navigation or cluster data needs to be edited by hand.
