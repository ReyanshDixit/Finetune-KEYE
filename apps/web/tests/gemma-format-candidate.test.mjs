import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseChoice } from '../src/ChoiceCard';
import { parseFlow } from '../src/FlowChart';

const dataset = resolve(process.cwd(), '../../datasets/keye-gemma4-format-quarantine-v1');
const rows = ['candidates.jsonl', 'holdout.jsonl'].flatMap(filename =>
  readFileSync(resolve(dataset, filename), 'utf8').trim().split('\n').map(line => JSON.parse(line)));
describe('Gemma candidate UI format fixtures', () => {
  for (const row of rows) {
    it(row.case_id + ' ' + row.category, () => {
      const answer = row.messages[1].content;
      if (row.category === 'poll') expect(parseChoice(answer)).toBeDefined();
      else if (row.category === 'flowchart') expect(parseFlow(answer)).toBeDefined();
      else expect(answer).toMatch(/^```python\n[\s\S]+\n```$/);
    });
  }
});
