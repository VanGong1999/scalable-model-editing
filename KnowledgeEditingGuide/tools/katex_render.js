const fs = require("fs");
const katex = require("katex");

const items = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const errors = [];
const out = items.map((it, i) => {
  try {
    return katex.renderToString(it.tex, {
      displayMode: it.display,
      throwOnError: true,
      strict: "ignore",
      trust: true,
    });
  } catch (e) {
    errors.push({ i, tex: it.tex.slice(0, 200), msg: String(e.message).slice(0, 200) });
    return katex.renderToString(it.tex, { displayMode: it.display, throwOnError: false, strict: "ignore" });
  }
});
fs.writeFileSync(process.argv[3], JSON.stringify({ out, errors }));
