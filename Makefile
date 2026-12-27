.PHONY: help install dev build preview check clean

help:
	@echo "elephant in the room — task runner"
	@echo ""
	@echo "  make install   install dependencies (one-time, ~2 min)"
	@echo "  make dev       start dev server at http://localhost:4321/writing/"
	@echo "  make build     build the static site into ./dist"
	@echo "  make preview   serve the built ./dist locally"
	@echo "  make check     type-check and validate content frontmatter"
	@echo "  make clean     remove node_modules, dist, and .astro cache"

install:
	npm install

dev:
	npm run dev

build:
	npm run build

preview:
	npm run preview

check:
	npm run check

clean:
	rm -rf node_modules dist .astro
