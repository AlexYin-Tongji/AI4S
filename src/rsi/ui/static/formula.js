/* Scientific formulas stored by M0 include both TeX and Unicode notation. */
const ResearchMath = (() => {
  const delimiters = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|(?<!\\)\$([^$\n]+?)\$/g;
  const proseChar = /[\p{Script=Han}，。；：、！？]/u;
  const mathHint = /[\\_^=<>≤≥≠≈∈∉∧∨∀∃∑ΣΠΔ+*/|]/u;

  function plainToTex(input) {
    return input
      .replace(/(?:Σ|(?<![A-Za-z\\])sum)(?=\s*[_^])/gu, '\\sum ')
      .replace(/(?<![A-Za-z])(theta|alpha|beta|gamma|delta|epsilon|eta|lambda|mu|pi|rho|sigma|tau)(?![A-Za-z])/g, '\\$1 ')
      .replace(/>=|<=|!=|->|·|~/g, symbol => ({
        '>=': '\\ge ', '<=': '\\le ', '!=': '\\ne ', '->': '\\to ', '·': '\\cdot ', '~': '\\sim ',
      })[symbol])
      .replace(/([∈∉])\s*\{([^{}]+)\}/gu, '$1\\{$2\\}')
      .replace(/(^|[^A-Za-z\\])(max|min|argmax|argmin|inf|sup|Var|log|exp|sin|cos|do)(?=[_({])/g,
        (_, prefix, name) => prefix + '\\operatorname{' + name + '}')
      .replace(/\b([A-Z][a-z]+(?:-[A-Z][a-z]+)+)\b/g, '\\text{$1}')
      .replace(/([_^])([A-Za-z][A-Za-z0-9]+)/g, '$1{\\mathrm{$2}}')
      .replace(/([_^])\{([A-Za-z]{2,})\}/g, '$1{\\mathrm{$2}}')
      .replace(/(?<![\\A-Za-z])([A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+)(?![A-Za-z])/g, '\\text{$1}')
      .replace(/\((\d+)\/(?:\(([\dA-Za-z]+)\)|([A-Za-z]+))\)/g,
        (_, n, grouped, single) => '\\frac{' + n + '}{' + (grouped || single) + '}');
  }

  function typeset(source, tex, escape, displayMode = false) {
    try {
      const math = katex.renderToString(tex, {
        output: 'mathml', displayMode, throwOnError: true, trust: false,
        strict: 'ignore', maxExpand: 300, maxSize: 12,
      });
      return '<span class="math-fragment">' + math + '</span>';
    } catch {
      return escape(source);
    }
  }

  function rawFormula(text, escape) {
    const fragments = [];
    let start = 0, depth = 0;
    function emit(end) {
      const segment = text.slice(start, end);
      const value = segment.trim();
      if (!value || !mathHint.test(value)) fragments.push(escape(segment));
      else {
        const offset = segment.indexOf(value);
        fragments.push(escape(segment.slice(0, offset)),
          typeset(value, value.includes('\\') ? value : plainToTex(value), escape),
          escape(segment.slice(offset + value.length)));
      }
      start = end;
    }
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (c === '{' || c === '[' || c === '(') depth++;
      if (c === '}' || c === ']' || c === ')') depth = Math.max(0, depth - 1);
      if (!depth && (proseChar.test(c) || c === '\n' || c === ';' || c === ',') &&
          !(c === ',' && (/\d{1,3}$/.test(text.slice(start,i)) && /^\d{3}\b/.test(text.slice(i+1))))) {
        emit(i);
        fragments.push(escape(c));
        if (c === ';' || c === ',') fragments.push('<wbr>');
        start = i + 1;
      }
    }
    emit(text.length);
    return fragments.join('');
  }

  function render(text, escape) {
    const source = String(text ?? '');
    let cursor = 0, output = '';
    for (const match of source.matchAll(delimiters)) {
      output += rawFormula(source.slice(cursor, match.index), escape);
      output += typeset(match[0], match[1] ?? match[2] ?? match[3] ?? match[4], escape, Boolean(match[1] || match[2]));
      cursor = match.index + match[0].length;
    }
    return output + rawFormula(source.slice(cursor), escape);
  }
  return { render };
})();
