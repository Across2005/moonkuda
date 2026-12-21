#!/usr/bin/env python3
"""Build docs/index.html (GitHub Pages /docs root) from the Chinese README.

The generated page embeds translate.js so overseas readers can switch the
whole rendered README to other languages in the browser.

Usage:
    python tools/build_i18n_docs.py
    python tools/build_i18n_docs.py --readme README.md --out docs/index.html
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import markdown

REPO_BLOB = "https://github.com/Across2005/moonkuda/blob/main/"
REPO_RAW = "https://raw.githubusercontent.com/Across2005/moonkuda/main/"
TRANSLATE_REPO = "https://github.com/xnx3/translate"
TRANSLATE_LICENSE = "MIT"

CSS = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans",
    "PingFang SC", "Microsoft YaHei", sans-serif;
  line-height: 1.65;
  color: #1f2328;
  background: #ffffff;
}
.page { max-width: 1120px; margin: 0 auto; padding: 28px 24px 80px; }
.hero {
  border: 1px solid #d0d7de;
  border-radius: 12px;
  padding: 18px 22px;
  margin-bottom: 22px;
  background: #f6f8fa;
}
.hero h1 { margin: 0 0 6px; font-size: 1.55rem; }
.hero p { margin: 6px 0; }
.badge {
  display: inline-block;
  padding: 2px 9px;
  border-radius: 999px;
  font-weight: 700;
  font-size: 0.85rem;
  color: #ffffff;
  background: #1f883d;
  margin-right: 6px;
}
.attribution {
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px dashed #afb8c1;
  font-size: 0.95rem;
}
.attribution a { color: #0969da; }
#readme {
  border: 1px solid #d0d7de;
  border-radius: 12px;
  padding: 8px 28px 28px;
  overflow-wrap: anywhere;
}
#readme h1, #readme h2 { border-bottom: 1px solid #d8dee4; padding-bottom: 6px; }
#readme table { border-collapse: collapse; display: block; overflow-x: auto; }
#readme th, #readme td { border: 1px solid #d0d7de; padding: 6px 10px; }
#readme th { background: #f6f8fa; }
#readme code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  background: #f6f8fa;
  padding: 1px 5px;
  border-radius: 5px;
  font-size: 0.9em;
}
#readme pre {
  background: #f6f8fa;
  padding: 12px 14px;
  border-radius: 8px;
  overflow-x: auto;
}
#readme pre code { background: transparent; padding: 0; }
#readme img { max-width: 100%; }
#readme a { color: #0969da; }
.footer-note {
  margin-top: 22px;
  font-size: 0.9rem;
  color: #57606a;
}
.lang-switcher {
  position: fixed;
  top: 12px;
  right: 12px;
  z-index: 9999;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 6px 10px;
  border: 1px solid #d0d7de;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.96);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
  backdrop-filter: blur(4px);
  font-size: 0.86rem;
}
.lang-switcher label { font-weight: 600; white-space: nowrap; }
.lang-switcher select {
  border: 1px solid #d0d7de;
  border-radius: 6px;
  padding: 2px 6px;
  background: #ffffff;
  color: #1f2328;
  font: inherit;
  max-width: 170px;
}
@media (max-width: 720px) {
  .lang-switcher { top: 6px; right: 6px; padding: 4px 8px; }
  .lang-switcher label { display: none; }
}
@media (prefers-color-scheme: dark) {
  body { color: #e6edf3; background: #0d1117; }
  .hero, #readme, #readme th, #readme code, #readme pre {
    background: #161b22;
    border-color: #30363d;
  }
  #readme h1, #readme h2, #readme th, #readme td { border-color: #30363d; }
  #readme a, .attribution a { color: #58a6ff; }
  .attribution { border-top-color: #30363d; }
  .footer-note { color: #8b949e; }
  .lang-switcher {
    background: rgba(22, 27, 34, 0.96);
    border-color: #30363d;
  }
  .lang-switcher select {
    background: #0d1117;
    color: #e6edf3;
    border-color: #30363d;
  }
}
"""


def rewrite_links(body: str) -> str:
    """Make relative README links work from the GitHub Pages /docs site."""

    def repl_attr(match: re.Match[str]) -> str:
        attr, quote, url = match.group(1), match.group(2), match.group(3)
        if (
            not url
            or url.startswith(("#", "http://", "https://", "mailto:", "//", "data:"))
        ):
            return match.group(0)
        base = REPO_RAW if attr.lower() == "src" else REPO_BLOB
        return f"{attr}={quote}{base}{url.lstrip('/')}{quote}"

    return re.sub(r'(href|src)=(["\'])([^"\']*)\2', repl_attr, body)


def build_html(readme_path: Path) -> str:
    md_text = readme_path.read_text(encoding="utf-8")
    body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
        output_format="html5",
    )
    body = rewrite_links(body)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MoonKUDA — 多语言文档 / Multilingual Docs</title>
<meta name="description" content="MoonKUDA 中文 README 多语言文档页，使用 translate.js 提供外文切换。">
<style>{CSS}</style>
</head>
<body>
<div class="lang-switcher" role="navigation" aria-label="Language">
  <label for="langSelect">🌐 语言 / Language</label>
  <select id="langSelect" aria-label="Select language">
    <option value="chinese_simplified">简体中文</option>
    <option value="chinese_traditional">繁體中文</option>
    <option value="english">English</option>
    <option value="japanese">日本語</option>
    <option value="korean">한국어</option>
    <option value="french">Français</option>
    <option value="deutsch">Deutsch</option>
    <option value="spanish">Español</option>
    <option value="italian">Italiano</option>
    <option value="portuguese">Português</option>
    <option value="russian">Русский</option>
    <option value="arabic">العربية</option>
  </select>
</div>
<div class="page">
  <div class="hero">
    <h1>MoonKUDA 多语言文档</h1>
    <p>
      本页由仓库中文 <code>README.md</code> 自动生成，并接入
      <a href="{TRANSLATE_REPO}" rel="noopener">translate.js</a>
      提供多语言自动切换：<strong>点击页面右上角“🌐 语言 / Language”下拉框选择语言</strong>。
      English / 日本語 / Deutsch / Français / Русский / 한국어 等可用浏览器切换。
    </p>
    <div class="attribution">
      <span class="badge">MIT</span>
      感谢 <strong>translate.js</strong> 作者
      <strong>管雷鸣（xnx3）</strong> 对 MoonKUDA 项目的关注与宣传帮助。
      上游仓库：<a href="{TRANSLATE_REPO}" rel="noopener">{TRANSLATE_REPO}</a>
      · 开源许可：<strong>{TRANSLATE_LICENSE}</strong>
      （本地副本 <code>docs/vendor/translate.js/LICENSE</code>）。
    </div>
  </div>
  <main id="readme">
{body}
  </main>
  <p class="footer-note">
    原始仓库：<a href="https://github.com/Across2005/moonkuda">github.com/Across2005/moonkuda</a>
    · GitLink：<a href="https://gitlink.org.cn/Across2005/moonkuda">gitlink.org.cn/Across2005/moonkuda</a>
    · 本页由 <code>tools/build_i18n_docs.py</code> 生成。
  </p>
</div>
<script src="./vendor/translate.js/translate.js"></script>
<script>
  translate.language.setLocal('chinese_simplified');
  translate.service.use('client.edge');
  translate.selectLanguageTag.show = false; // use the fixed top-right selector
  translate.listener.start();
  translate.execute();
  (function () {{
    var sel = document.getElementById('langSelect');
    if (!sel) return;
    sel.addEventListener('change', function () {{
      translate.changeLanguage(sel.value);
    }});
  }})();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--readme", default="README.md")
    parser.add_argument("--out", default="docs/index.html")
    args = parser.parse_args()
    readme_path = Path(args.readme)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_html(readme_path), encoding="utf-8", newline="\n")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
