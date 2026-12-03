-- Turn Quarto's GFM output into Markdown that Jekyll (kramdown + MathJax, AcademicPages theme) renders well.
-- Runs after Quarto's own filters (see `filters: [quarto, jekyll.lua]` in the notebook front matter).

local RAW = "commonmark"   -- the GFM writer passes "commonmark" raw blocks through untouched

-- Math: kramdown only protects math written as $$...$$ (it hands it to MathJax as \(...\) or \[...\]).
-- Single-dollar math would be parsed as Markdown, turning _ and * into italics.
function Math(el)
  if el.mathtype == "DisplayMath" then
    return pandoc.RawInline(RAW, "\n$$\n" .. el.text .. "\n$$\n")
  end
  return pandoc.RawInline(RAW, "$$" .. el.text .. "$$")
end

-- Code-fold: put each code cell in a closed <details> box. markdown="1" lets kramdown still
-- highlight the fenced code inside it.
function CodeBlock(el)
  if el.classes:includes("python") or el.classes:includes("cell-code") then
    return {
      pandoc.RawBlock(RAW, '<details markdown="1">\n<summary>Show code</summary>'),
      el,
      pandoc.RawBlock(RAW, "</details>"),
    }
  end
end

-- pandas adds a <style> block to every DataFrame; the site's CSS styles tables already.
function RawBlock(el)
  if el.format == "html" and el.text:match("<style") then
    return {}
  end
end

-- kramdown does not parse Markdown inside a raw <div>, so unwrap cell wrappers. (Figure and table
-- containers are added after this filter runs; render_post.py removes those.)
function Div(el)
  return el.content
end

-- Body: the theme's table of contents box first; then {% raw %} so Liquid leaves code like {{ }} alone.
function Pandoc(doc)
  table.insert(doc.blocks, 1, pandoc.RawBlock(RAW, "{% include toc %}\n\n{% raw %}"))
  table.insert(doc.blocks, pandoc.RawBlock(RAW, "{% endraw %}"))
  doc.meta.title = nil   -- the theme prints the title itself
  return doc
end
