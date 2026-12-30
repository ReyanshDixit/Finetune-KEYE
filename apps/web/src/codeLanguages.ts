type Presentation = { name: string; icon?: string; lightPlate?: boolean; database?: boolean };

const presentations = new Map<string, Presentation>();
function add(aliases: string[], name: string, icon?: string, lightPlate = false, database = false) {
  for (const alias of aliases) presentations.set(alias, { name, icon, lightPlate, database });
}

add(['python', 'python3', 'py', 'py3'], 'Python', 'python');
add(['java'], 'Java', 'java');
add(['rust', 'rs'], 'Rust', 'rust', true);
add(['go', 'golang'], 'Go', 'go');
add(['javascript', 'js', 'mjs', 'cjs'], 'JavaScript', 'javascript');
add(['jsx'], 'JavaScript (JSX)', 'javascript');
add(['typescript', 'ts', 'mts', 'cts'], 'TypeScript', 'typescript');
add(['tsx'], 'TypeScript (TSX)', 'typescript');
add(['c', 'h'], 'C', 'c');
add(['cpp', 'c++', 'cxx', 'cc', 'hpp'], 'C++', 'cplusplus');
add(['csharp', 'c#', 'cs'], 'C#', 'csharp');
add(['sql', 'tsql', 'plsql'], 'SQL', undefined, false, true);
add(['mysql'], 'MySQL', 'mysql');
add(['sqlite', 'sqlite3'], 'SQLite', 'sqlite');
add(['postgresql', 'postgres', 'pgsql', 'psql'], 'PostgreSQL', 'postgresql');
add(['bash'], 'Bash', 'bash');
add(['sh', 'shell', 'zsh', 'fish'], 'Shell');
add(['powershell', 'pwsh', 'ps1'], 'PowerShell');
add(['ruby', 'rb'], 'Ruby', 'ruby');
add(['kotlin', 'kt', 'kts'], 'Kotlin', 'kotlin');
add(['swift'], 'Swift', 'swift');
add(['html', 'html5'], 'HTML', 'html5');
add(['css', 'css3'], 'CSS', 'css3');
add(['php'], 'PHP', 'php');
add(['json', 'jsonc', 'keye-choice'], 'JSON', 'json', true);
add(['yaml', 'yml'], 'YAML', 'yaml', true);
add(['github-tree'], 'GitHub repository', 'github', true);
add(['markdown', 'md'], 'Markdown', 'markdown', true);
add(['xml', 'svg'], 'XML');
add(['text', 'txt', 'plaintext'], 'Plain text');

export function codeLanguage(language?: string): Presentation {
  return presentations.get(language?.toLowerCase() ?? '') ?? { name: 'Code' };
}

export function repositoryTreeRequested(prompt?: string): boolean {
  return typeof prompt === 'string' && prompt.length <= 2000 && /\bgithub\b/i.test(prompt)
    && /\b(?:repo|repository)\b/i.test(prompt) && /\b(?:structure|tree|layout|folder|directories|files)\b/i.test(prompt)
    && /\b(?:show|send|provide|give|write|create|generate|design|propose|draft|display|print|list)\b/i.test(prompt);
}

export function presentationLanguage(language: string | undefined, text: unknown, repositoryTree: boolean): string | undefined {
  if (!repositoryTree || typeof text !== 'string' || text.length > 32000 || (language && !/^(?:text|txt|plaintext)$/i.test(language))) return language;
  const rows = text.split(/\r?\n/).filter(line => /^\s*(?:[│|]\s*)*(?:├──|└──|\|--|`--)\s+\S/u.test(line));
  return rows.length >= 2 ? 'github-tree' : language;
}
